!pip install -q "tf2onnx>=1.18.0" onnx onnxruntime scikit-learn matplotlib seaborn

import tensorflow as tf
import keras
import numpy as np

print("TF:", tf.__version__, "| Keras:", keras.__version__, "| NumPy:", np.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))

import os, json, math, shutil, time, subprocess, sys, hashlib, inspect
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score

import tensorflow as tf
import keras
from keras import layers, ops, mixed_precision

# Reproducibility
SEED = 42
keras.utils.set_random_seed(SEED)

# Paths
WORK_DIR = Path("/kaggle/working")
CKPT_PATH = WORK_DIR / "best_model.keras"
SAVED_MODEL_DIR = WORK_DIR / "saved_model"
ONNX_PATH = WORK_DIR / "retinal_model.onnx"
LABELS_PATH = WORK_DIR / "class_labels.json"
CAM_WEIGHTS_PATH = WORK_DIR / "cam_weights.npy"
BENCHMARK_PATH = WORK_DIR / "benchmark.json"

# Hyperparameters
IMG_SIZE = 224
PER_REPLICA_BATCH = 32
PHASE1_EPOCHS = 20
PHASE2_EPOCHS = 60
PHASE1_LR = 1e-3
PHASE2_LR = 1e-4
UNFREEZE_TOP_N = 60
AUX_LOSS_WEIGHT = 0.3
LABEL_SMOOTHING = 0.05
DROPOUT_RATE = 0.4
DROP_CONNECT_RATE = 0.2

mixed_precision.set_global_policy("mixed_float16")

strategy = tf.distribute.MirroredStrategy()
NUM_REPLICAS = strategy.num_replicas_in_sync
GLOBAL_BATCH_SIZE = PER_REPLICA_BATCH * NUM_REPLICAS
print(f"Replicas in sync: {NUM_REPLICAS} | Global batch size: {GLOBAL_BATCH_SIZE}")

# --- Dataset Discovery ---
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

DATA_DIR = Path(
    "/kaggle/input/datasets/gunavenkatdoddi/eye-diseases-classification/dataset"
)
assert DATA_DIR.exists(), f"Dataset not found: {DATA_DIR}"

class_names = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])
NUM_CLASSES = len(class_names)
NORMAL_IDX = class_names.index("normal")
print("Dataset:", DATA_DIR)
print("Classes:", class_names)

paths, labels = [], []
for idx, cname in enumerate(class_names):
    for fp in sorted((DATA_DIR / cname).iterdir()):
        if fp.suffix.lower() in VALID_EXTS:
            paths.append(str(fp))
            labels.append(idx)

paths = np.array(paths)
labels = np.array(labels, dtype=np.int32)
print(f"Total images: {len(paths)}")

# Stratified 70 / 15 / 15 split
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    paths, labels, test_size=0.30, stratify=labels, random_state=SEED
)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.50, stratify=temp_labels, random_state=SEED
)
print(f"Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")

# Exact-duplicate leakage verification
def get_hashes(path_list):
    return {hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in path_list}

tr_h, va_h, te_h = get_hashes(train_paths), get_hashes(val_paths), get_hashes(test_paths)
print(
    f"Exact hash overlaps -> Train-Val: {len(tr_h & va_h)} | "
    f"Train-Test: {len(tr_h & te_h)} | Val-Test: {len(va_h & te_h)}"
)
assert not (tr_h & va_h), "Train-Val leakage detected"
assert not (tr_h & te_h), "Train-Test leakage detected"
assert not (va_h & te_h), "Val-Test leakage detected"

# Balanced class weights (applied to training ONLY)
cw_vals = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=train_labels)
CLASS_WEIGHTS = tf.constant(cw_vals, dtype=tf.float32)
print("Class weights:", dict(zip(class_names, np.round(cw_vals, 3))))

# FP32 training-only augmentation (kept OUTSIDE model graph so ONNX stays clean)
def _fallback_gaussian_blur(images, sigma=0.5):
    k = tf.constant([-1.0, 0.0, 1.0], dtype=tf.float32)
    g1d = tf.exp(-0.5 * (k / sigma) ** 2)
    g1d /= tf.reduce_sum(g1d)
    g2d = tf.tensordot(g1d, g1d, axes=0)
    kernel = tf.reshape(g2d, (3, 3, 1, 1))
    kernel = tf.tile(kernel, [1, 1, 3, 1])
    return tf.nn.depthwise_conv2d(images, kernel, strides=[1, 1, 1, 1], padding="SAME")

geom_and_color_aug = keras.Sequential(
    [
        layers.RandomFlip("horizontal", seed=SEED, dtype="float32"),
        layers.RandomRotation(0.05, seed=SEED, dtype="float32"),      # ±18°
        layers.RandomZoom(0.10, seed=SEED, dtype="float32"),
        layers.RandomContrast(factor=0.15, value_range=(0, 255), seed=SEED, dtype="float32"),
        
    ],
    name="train_augment",
)
HAS_KERAS_BLUR = hasattr(layers, "RandomGaussianBlur")
blur_layer = (
    layers.RandomGaussianBlur(
        factor=(0.0, 0.35), kernel_size=3, sigma=(0.3, 0.6),
        value_range=(0, 255), seed=SEED, dtype="float32"
    )
    if HAS_KERAS_BLUR
    else None
)

def decode_resize(path, label, training=False):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method="bilinear")
    img = tf.cast(img, tf.float32)

    y_onehot = tf.one_hot(label, depth=NUM_CLASSES, dtype=tf.float32)
    y_abnormal = tf.expand_dims(tf.cast(tf.not_equal(label, NORMAL_IDX), tf.float32), axis=-1)
    sw_disease = (
        tf.gather(CLASS_WEIGHTS, label) if training else tf.constant(1.0, dtype=tf.float32)
    )
    sw_abnormal = tf.constant(1.0, dtype=tf.float32)

    return img, {"disease_class": y_onehot, "abnormal_flag": y_abnormal}, {
        "disease_class": sw_disease,
        "abnormal_flag": sw_abnormal,
    }

def augment_batch(images, targets, weights):
    images = geom_and_color_aug(images, training=True)
    images = tf.cast(images, tf.float32)
    images = images + tf.random.normal(tf.shape(images), mean=0.0, stddev=3.0, dtype=tf.float32)
    if blur_layer is not None:
        images = blur_layer(images, training=True)
    else:
        do_blur = tf.random.uniform(()) < 0.35
        images = tf.cond(do_blur, lambda: _fallback_gaussian_blur(images), lambda: images)
    images = tf.clip_by_value(tf.cast(images, tf.float32), 0.0, 255.0)
    return images, targets, weights

def make_dataset(fp_arr, lbl_arr, training=False):
    ds = tf.data.Dataset.from_tensor_slices((fp_arr, lbl_arr))
    if training:
        ds = ds.shuffle(len(fp_arr), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, l: decode_resize(p, l, training), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(GLOBAL_BATCH_SIZE, drop_remainder=False)
    if training:
        ds = ds.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    opts = tf.data.Options()
    opts.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
    return ds.with_options(opts)

train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds = make_dataset(val_paths, val_labels, training=False)
test_ds = make_dataset(test_paths, test_labels, training=False)

# --- Check constructor compatibility ---
EFF_SIG = inspect.signature(keras.applications.EfficientNetB0).parameters
MHSA_SIG = inspect.signature(layers.MultiHeadAttention).parameters

# --- Build Model ---
def build_dualscale_fusion_b0(
    num_classes=NUM_CLASSES,
    img_size=IMG_SIZE,
    weights="imagenet",
    drop_connect_rate=DROP_CONNECT_RATE,
    dropout_rate=DROPOUT_RATE,
):
    inp = keras.Input(shape=(img_size, img_size, 3), dtype="float32", name="fundus_image")

    eff_kwargs = dict(include_top=False, weights=weights, input_tensor=inp)
    if "drop_connect_rate" in EFF_SIG:
        eff_kwargs["drop_connect_rate"] = drop_connect_rate
    base = keras.applications.EfficientNetB0(**eff_kwargs)
    base.trainable = False

    # Branch A — Fine lesions: spatial attention at 14x14 BEFORE downsampling
    fine_tap = base.get_layer("block5c_add").output
    fine = layers.SeparableConv2D(
        256, kernel_size=3, strides=1, padding="same", use_bias=False, name="branch_a_sepconv"
    )(fine_tap)
    fine = layers.BatchNormalization(name="branch_a_bn")(fine)
    fine = layers.Activation("swish", name="branch_a_act")(fine)

    avg_map = ops.mean(fine, axis=-1, keepdims=True)
    max_map = ops.max(fine, axis=-1, keepdims=True)
    gate_in = layers.Concatenate(axis=-1, name="branch_a_gate_concat")([avg_map, max_map])
    spatial_gate = layers.Conv2D(
        1, kernel_size=7, padding="same", activation="sigmoid", name="branch_a_spatial_gate"
    )(gate_in)
    branch_a = layers.Multiply(name="branch_a_gated")([fine, spatial_gate])
    branch_a = layers.AveragePooling2D(
        pool_size=2, strides=2, padding="same", name="branch_a_downsample"
    )(branch_a)

    # Branch B — Global context: dynamic spatial dimensions + flash_attention=False
    global_tap = base.get_layer("top_activation").output
    proj_b = layers.Conv2D(256, kernel_size=1, padding="same", use_bias=False, name="branch_b_proj")(global_tap)
    proj_b = layers.BatchNormalization(name="branch_b_bn")(proj_b)
    proj_b = layers.Activation("swish", name="branch_b_act")(proj_b)

    h, w = proj_b.shape[1], proj_b.shape[2]
    assert branch_a.shape[1:3] == (h, w), f"Shape mismatch: {branch_a.shape[1:3]} vs {(h, w)}"

    tokens = layers.Reshape((h * w, 256), name="branch_b_to_tokens")(proj_b)
    mhsa_kwargs = dict(num_heads=4, key_dim=64, dropout=0.1, name="branch_b_mhsa")
    if "flash_attention" in MHSA_SIG:
        mhsa_kwargs["flash_attention"] = False
    attn = layers.MultiHeadAttention(**mhsa_kwargs)(tokens, tokens)
    tokens = layers.Add(name="branch_b_attn_res")([tokens, attn])
    tokens = layers.LayerNormalization(epsilon=1e-5, name="branch_b_ln")(tokens)
    branch_b = layers.Reshape((h, w, 256), name="branch_b_to_grid")(tokens)

    # Fusion Block + BatchNormalization before GAP (CAM tapped from fusion_bn)
    add_ab = layers.Add(name="fusion_add_ab")([branch_a, branch_b])
    sig_b = layers.Activation("sigmoid", name="fusion_sigmoid_b")(branch_b)
    cross_mul = layers.Multiply(name="fusion_cross_mul")([branch_a, sig_b])
    fused = layers.Add(name="fusion_skip_add")([add_ab, cross_mul, proj_b])
    fused = layers.BatchNormalization(name="fusion_bn")(fused)

    # Dual Head (FP32)
    gap = layers.GlobalAveragePooling2D(name="head_gap")(fused)
    drop = layers.Dropout(dropout_rate, name="head_dropout")(gap)
    disease_out = layers.Dense(num_classes, activation="softmax", dtype="float32", name="disease_class")(drop)
    abnormal_out = layers.Dense(1, activation="sigmoid", dtype="float32", name="abnormal_flag")(drop)

    model = keras.Model(
        inputs=inp,
        outputs={"disease_class": disease_out, "abnormal_flag": abnormal_out},
        name="DualScale_FusionB0",
    )
    return model, base

def compile_dual_model(model, optimizer):
    model.compile(
        optimizer=optimizer,
        loss={
            "disease_class": keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
            "abnormal_flag": keras.losses.BinaryCrossentropy(),
        },
        loss_weights={"disease_class": 1.0, "abnormal_flag": AUX_LOSS_WEIGHT},
        metrics={
            "disease_class": [
                keras.metrics.CategoricalAccuracy(name="acc"),
                keras.metrics.AUC(
                    name="auc", multi_label=True, num_labels=NUM_CLASSES, num_thresholds=500
                ),
            ],
            "abnormal_flag": [
                keras.metrics.BinaryAccuracy(name="bin_acc"),
                keras.metrics.AUC(name="bin_auc"),
            ],
        },
    )

with strategy.scope():
    model, backbone = build_dualscale_fusion_b0(weights="imagenet")
    compile_dual_model(model, keras.optimizers.AdamW(learning_rate=PHASE1_LR, weight_decay=1e-4))

print(f"Total params: {model.count_params():,}")

# --- Phase 1: Warmup (no early stopping) ---
ckpt_p1 = keras.callbacks.ModelCheckpoint(
    filepath=str(CKPT_PATH), monitor="val_loss", mode="min", save_best_only=True, verbose=1
)
p1_callbacks = [
    ckpt_p1,
    keras.callbacks.TerminateOnNaN(),
    keras.callbacks.CSVLogger(str(WORK_DIR / "phase1_log.csv"), append=False),
]

print(f"\n=== Phase 1: {PHASE1_EPOCHS} epochs (backbone frozen) ===")
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=PHASE1_EPOCHS, callbacks=p1_callbacks, verbose=1)
best_p1_val_loss = min(hist1.history["val_loss"])

# --- Phase 2: Fine-tuning (no early stopping) ---
steps_per_epoch = math.ceil(len(train_paths) / GLOBAL_BATCH_SIZE)
total_p2_steps = steps_per_epoch * PHASE2_EPOCHS

with strategy.scope():
    model.load_weights(str(CKPT_PATH))
    backbone.trainable = True
    for layer in backbone.layers[:-UNFREEZE_TOP_N]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=PHASE2_LR, decay_steps=total_p2_steps, alpha=0.01
    )
    compile_dual_model(model, keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4))

ckpt_p2 = keras.callbacks.ModelCheckpoint(
    filepath=str(CKPT_PATH),
    monitor="val_loss",
    mode="min",
    save_best_only=True,
    initial_value_threshold=best_p1_val_loss,
    verbose=1,
)
p2_callbacks = [
    ckpt_p2,
    keras.callbacks.TerminateOnNaN(),
    keras.callbacks.CSVLogger(str(WORK_DIR / "phase2_log.csv"), append=False),
]

print(f"\n=== Phase 2: {PHASE2_EPOCHS} epochs (top {UNFREEZE_TOP_N} layers unfrozen, BN frozen) ===")
hist2 = model.fit(train_ds, validation_data=val_ds, epochs=PHASE2_EPOCHS, callbacks=p2_callbacks, verbose=1)

# --- Test Evaluation & Plots ---
model.load_weights(str(CKPT_PATH))
preds = model.predict(test_ds, verbose=0)
y_prob_disease = preds["disease_class"]
y_prob_abn = 1.0 - y_prob_disease[:, NORMAL_IDX]  # Consistent with disease head
y_pred = np.argmax(y_prob_disease, axis=1)
y_true_abn = (test_labels != NORMAL_IDX).astype(int)

test_acc = float(np.mean(y_pred == test_labels))
macro_f1 = float(f1_score(test_labels, y_pred, average="macro"))
auc_ovr = float(roc_auc_score(test_labels, y_prob_disease, multi_class="ovr", average="macro"))
auc_abn = float(roc_auc_score(y_true_abn, y_prob_abn))

print(f"\nKeras Test Acc: {test_acc:.4f} | Macro-F1: {macro_f1:.4f} | Macro AUC (OvR): {auc_ovr:.4f} | Abnormal AUC: {auc_abn:.4f}\n")
print(classification_report(test_labels, y_pred, target_names=class_names, digits=4))

phase_boundary = len(hist1.history["loss"]) - 0.5
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist1.history["loss"] + hist2.history["loss"], label="Train Loss")
axes[0].plot(hist1.history["val_loss"] + hist2.history["val_loss"], label="Val Loss")
axes[0].axvline(phase_boundary, ls="--", color="gray", label="Phase 2 start")
axes[0].set_title("Total Loss"); axes[0].legend()

axes[1].plot(hist1.history["disease_class_acc"] + hist2.history["disease_class_acc"], label="Train Acc")
axes[1].plot(hist1.history["val_disease_class_acc"] + hist2.history["val_disease_class_acc"], label="Val Acc")
axes[1].axvline(phase_boundary, ls="--", color="gray", label="Phase 2 start")
axes[1].set_title("Disease Class Accuracy"); axes[1].legend()
plt.tight_layout()
plt.savefig(WORK_DIR / "training_curves.png", dpi=150)
plt.show()

cm = confusion_matrix(test_labels, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Test Confusion Matrix")
plt.tight_layout()
plt.savefig(WORK_DIR / "confusion_matrix.png", dpi=150)
plt.show()


import onnx
import onnxruntime as ort

# Switch to pure FP32 on CPU before export
mixed_precision.set_global_policy("float32")

with tf.device("/CPU:0"):
    export_base, _ = build_dualscale_fusion_b0(weights=None)
    export_base.load_weights(str(CKPT_PATH))

    # Tap CAM directly from fusion_bn (the exact feature map preceding GAP)
    export_model = keras.Model(
        inputs=export_base.input,
        outputs={
            "disease_class": export_base.get_layer("disease_class").output,
            "abnormal_flag": export_base.get_layer("abnormal_flag").output,
            "cam_features": export_base.get_layer("fusion_bn").output,
        },
        name="DualScale_FusionB0_Serving",
    )

    cam_kernel = export_base.get_layer("disease_class").get_weights()[0]
    np.save(CAM_WEIGHTS_PATH, cam_kernel)

    LABELS_PATH.write_text(
        json.dumps(
            {
                "idx_to_label": {str(i): name for i, name in enumerate(class_names)},
                "normal_idx": NORMAL_IDX,
                "img_size": IMG_SIZE,
                "input_range": [0, 255],
            },
            indent=2,
        )
    )

    if SAVED_MODEL_DIR.exists():
        shutil.rmtree(SAVED_MODEL_DIR)
    export_model.export(str(SAVED_MODEL_DIR), format="tf_saved_model")

subprocess.run(
    [
        sys.executable, "-m", "tf2onnx.convert",
        "--saved-model", str(SAVED_MODEL_DIR),
        "--output", str(ONNX_PATH),
        "--opset", "15",
    ],
    check=True,
)
print(f"Exported ONNX: {ONNX_PATH}")

# Structural validation
onnx.checker.check_model(str(ONNX_PATH))
print("ONNX structural validation passed.")

# Load ONNX Runtime on CPU
sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
in_meta = sess.get_inputs()[0]

# Shape-based output mapping (survives tf2onnx renaming)
output_map = {}
for om in sess.get_outputs():
    shape = om.shape
    if len(shape) == 2 and shape[-1] == NUM_CLASSES:
        output_map["disease_class"] = om.name
    elif len(shape) == 2 and shape[-1] == 1:
        output_map["abnormal_flag"] = om.name
    elif len(shape) == 4 and shape[-1] == 256:
        output_map["cam_features"] = om.name

assert set(output_map) == {"disease_class", "abnormal_flag", "cam_features"}, (
    f"Unexpected ONNX outputs: {[(o.name, o.shape) for o in sess.get_outputs()]}"
)

metadata = json.loads(LABELS_PATH.read_text())
metadata["onnx_output_map"] = output_map
metadata["onnx_input_name"] = in_meta.name
LABELS_PATH.write_text(json.dumps(metadata, indent=2))
print("Saved ONNX I/O map:", output_map)

# Numerical parity check (both mixed-precision original AND FP32 Keras vs ONNX)
sample_imgs = []
for p in test_paths[:8]:
    raw = tf.io.read_file(p)
    im = tf.image.resize(tf.io.decode_image(raw, channels=3, expand_animations=False), [IMG_SIZE, IMG_SIZE])
    sample_imgs.append(tf.cast(im, tf.float32).numpy())
sample_batch = np.stack(sample_imgs, axis=0)

original_outs = model(sample_batch, training=False)
keras_outs = export_model(sample_batch, training=False)
keys = list(output_map)
ort_outs = dict(zip(keys, sess.run([output_map[k] for k in keys], {in_meta.name: sample_batch})))

orig_vs_onnx_diffs = {}
for key in ["disease_class", "abnormal_flag"]:
    diff = float(np.max(np.abs(original_outs[key].numpy() - ort_outs[key])))
    orig_vs_onnx_diffs[key] = diff
    print(f"Original (MP) vs ONNX [{key}]: {diff:.6e}")

fp32_vs_onnx_diffs = {}
for key in output_map:
    diff = float(np.max(np.abs(keras_outs[key].numpy() - ort_outs[key])))
    fp32_vs_onnx_diffs[key] = diff
    print(f"FP32 Keras vs ONNX    [{key}]: {diff:.6e}")
    np.testing.assert_allclose(keras_outs[key].numpy(), ort_outs[key], rtol=1e-3, atol=1e-4)

# Full test set evaluation using ONNX Runtime
onnx_probs = []
for images, _, _ in test_ds:
    probs = sess.run([output_map["disease_class"]], {in_meta.name: images.numpy()})[0]
    onnx_probs.append(probs)

onnx_probs = np.concatenate(onnx_probs, axis=0)
onnx_pred = np.argmax(onnx_probs, axis=1)
onnx_acc = float(np.mean(onnx_pred == test_labels))
onnx_f1 = float(f1_score(test_labels, onnx_pred, average="macro"))
print(f"\nONNX Test Acc: {onnx_acc:.4f} | ONNX Macro-F1: {onnx_f1:.4f}")

# Latency benchmark (batch=1, 10 warmup + 100 timed runs)
single_in = sample_batch[:1]
for _ in range(10):
    sess.run(None, {in_meta.name: single_in})

latencies = []
for _ in range(100):
    t0 = time.perf_counter()
    sess.run(None, {in_meta.name: single_in})
    latencies.append((time.perf_counter() - t0) * 1000.0)

benchmark = {
    "model": "DualScale-FusionB0 (Separable Branch A, 14x14 Attn, fusion_bn)",
    "total_params": int(export_base.count_params()),
    "keras_ckpt_mb": round(CKPT_PATH.stat().st_size / (1024 ** 2), 2),
    "onnx_fp32_mb": round(ONNX_PATH.stat().st_size / (1024 ** 2), 2),
    "latency_mean_ms": round(float(np.mean(latencies)), 2),
    "latency_median_ms": round(float(np.median(latencies)), 2),
    "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
    "keras_test_accuracy": round(test_acc, 4),
    "keras_test_macro_f1": round(macro_f1, 4),
    "keras_test_macro_auc_ovr": round(auc_ovr, 4),
    "keras_test_abnormal_auc": round(auc_abn, 4),
    "onnx_test_accuracy": round(onnx_acc, 4),
    "onnx_test_macro_f1": round(onnx_f1, 4),
    "parity_fp32_vs_onnx_max_diff": {k: round(v, 7) for k, v in fp32_vs_onnx_diffs.items()},
    "parity_mp_vs_onnx_max_diff": {k: round(v, 7) for k, v in orig_vs_onnx_diffs.items()},
    "onnx_input_name": in_meta.name,
    "onnx_output_map": output_map,
    "onnxruntime_version": ort.__version__,
    "tensorflow_version": tf.__version__,
    "keras_version": keras.__version__,
}
BENCHMARK_PATH.write_text(json.dumps(benchmark, indent=2))
print("\nSaved benchmark.json:\n", json.dumps(benchmark, indent=2))
