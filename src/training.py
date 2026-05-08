# =============================================================================
# AI Hand Gesture Recognition — Training Script
# =============================================================================
# Architecture : EfficientNetV2B3 (pretrained on ImageNet)
# Dataset      : Kaggle Hand Sign Images (36,000 images, 36 classes)
# Classes      : A-Z (26 letters) + 0-9 (10 digits) = 36 total
# Platform     : Kaggle (T4 x2 GPU) — run this on Kaggle notebooks
# Result       : 99.92% test accuracy
#
# HOW TO RUN:
#   1. Upload this file to Kaggle as a notebook
#   2. Enable GPU accelerator (T4 x2)
#   3. Add dataset: codetraveller/hand-sign-images
#   4. Run all cells top to bottom
# =============================================================================


# =============================================================================
# CELL 1 — Install Dependencies & Imports
# =============================================================================

import subprocess
subprocess.run(["pip", "install", "-q", "albumentations", "opencv-python-headless"])

import os
import random
import warnings
import math
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from pathlib import Path
from collections import Counter

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
from tensorflow.keras.applications import EfficientNetV2B3
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings('ignore')

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# GPU check
gpus = tf.config.list_physical_devices('GPU')
print(f'TensorFlow  : {tf.__version__}')
print(f'GPUs found  : {len(gpus)} — {[g.name for g in gpus]}')

# Mixed precision — speeds up training on GPU (float16 weights, float32 gradients)
tf.keras.mixed_precision.set_global_policy('mixed_float16')
print('Mixed precision float16 set ✓')


# =============================================================================
# CELL 2 — Configuration
# =============================================================================

class CFG:
    # Paths (Kaggle specific)
    DATA_DIR        = '/kaggle/input/datasets/codetraveller/hand-sign-images/original_images'
    OUTPUT_DIR      = '/kaggle/working'
    MODEL_PATH      = '/kaggle/working/best_gesture_model.keras'

    # Image settings
    IMG_SIZE        = 128           # input image size (128x128 pixels)
    NUM_CLASSES     = 36            # 0-9 + A-Z
    TRAIN_SPLIT     = 0.80          # 80% training
    VAL_SPLIT       = 0.10          # 10% validation
    TEST_SPLIT      = 0.10          # 10% test

    # Phase 1 — train classification head only (backbone frozen)
    BATCH_SIZE      = 16
    EPOCHS_HEAD     = 10
    LR_HEAD         = 1e-3          # higher LR for head-only training

    # Phase 2 — fine-tune full model (backbone unfrozen from layer 80)
    EPOCHS_FINETUNE = 50
    LR_FINETUNE     = 5e-5          # lower LR for fine-tuning
    UNFREEZE_FROM   = 80            # unfreeze backbone from this layer index

    # Regularization
    DROPOUT         = 0.35          # dropout rate in classification head
    LABEL_SMOOTHING = 0.05          # prevents overconfidence
    WEIGHT_DECAY    = 1e-4          # L2 regularization

    SEED            = 42

# 36 class names: digits first, then letters
CLASS_NAMES = [str(i) for i in range(10)] + [chr(c) for c in range(ord('A'), ord('Z')+1)]
print(f'Classes ({len(CLASS_NAMES)}): {CLASS_NAMES}')


# =============================================================================
# CELL 3 — Dataset Loading & Exploratory Data Analysis
# =============================================================================

data_dir = Path(CFG.DATA_DIR)
all_paths, all_labels = [], []

for idx, cls in enumerate(CLASS_NAMES):
    cls_dir = data_dir / cls
    if not cls_dir.exists():
        print(f'WARNING: {cls_dir} not found')
        continue
    imgs = list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.png'))
    all_paths.extend(imgs)
    all_labels.extend([idx] * len(imgs))

print(f'Total images : {len(all_paths)}')
print(f'Classes      : {len(set(all_labels))}')
print(f'Per class    : {Counter(all_labels).most_common(1)[0][1]} (most common)')

# Plot class distribution
fig, ax = plt.subplots(figsize=(16, 4))
counts = Counter(all_labels)
ax.bar([CLASS_NAMES[i] for i in range(36)], [counts[i] for i in range(36)], color='#4f9cf9')
ax.set_title('Class Distribution — 1000 images per class (balanced dataset)', fontweight='bold')
ax.set_xlabel('Class')
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig(f'{CFG.OUTPUT_DIR}/class_distribution.png', dpi=120)
plt.show()


# =============================================================================
# CELL 4 — Train/Val/Test Split
# =============================================================================

# Shuffle with fixed seed for reproducibility
combined = list(zip(all_paths, all_labels))
random.shuffle(combined)
all_paths, all_labels = zip(*combined)
all_paths  = [str(p) for p in all_paths]
all_labels = list(all_labels)

n       = len(all_paths)
n_train = int(n * CFG.TRAIN_SPLIT)
n_val   = int(n * CFG.VAL_SPLIT)

train_paths  = all_paths[:n_train]
train_labels = all_labels[:n_train]
val_paths    = all_paths[n_train:n_train+n_val]
val_labels   = all_labels[n_train:n_train+n_val]
test_paths   = all_paths[n_train+n_val:]
test_labels  = all_labels[n_train+n_val:]

print(f'Train : {len(train_paths):,}')
print(f'Val   : {len(val_paths):,}')
print(f'Test  : {len(test_paths):,}')


# =============================================================================
# CELL 5 — Data Augmentation Pipeline
# =============================================================================

# Augmentation applied ONLY to training data
# Helps model generalize to real-world conditions (lighting, rotation, etc.)

def augment_image(image):
    """Apply random augmentations to training images."""

    # Random horizontal flip (50% chance)
    image = tf.image.random_flip_left_right(image)

    # Random brightness and contrast (simulate lighting changes)
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)

    # Random saturation and hue (simulate camera color variation)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.image.random_hue(image, max_delta=0.1)

    # Clip values to valid range [0, 255]
    image = tf.clip_by_value(image, 0, 255)
    return image


def cutout(image, pad_size=20):
    """
    Cutout augmentation — randomly masks a square region.
    Forces model to learn from partial hand views.
    """
    h, w = CFG.IMG_SIZE, CFG.IMG_SIZE
    center_y = tf.random.uniform([], 0, h, dtype=tf.int32)
    center_x = tf.random.uniform([], 0, w, dtype=tf.int32)

    y1 = tf.maximum(0, center_y - pad_size)
    y2 = tf.minimum(h, center_y + pad_size)
    x1 = tf.maximum(0, center_x - pad_size)
    x2 = tf.minimum(w, center_x + pad_size)

    # Build mask using tf.cond (works in graph mode)
    top    = image[:y1, :, :]
    middle = tf.concat([
        image[y1:y2, :x1, :],
        tf.zeros([y2-y1, x2-x1, 3], dtype=image.dtype),
        image[y1:y2, x2:, :]
    ], axis=1)
    bottom = image[y2:, :, :]

    image = tf.concat([top, middle, bottom], axis=0)
    image.set_shape([h, w, 3])
    return image


def random_rotate(image, max_angle=15):
    """Random rotation up to ±15 degrees."""
    import tensorflow_addons as tfa
    angle = tf.random.uniform([], -max_angle, max_angle) * (math.pi / 180)
    return tfa.image.rotate(image, angle, interpolation='BILINEAR')


# =============================================================================
# CELL 6 — TensorFlow Dataset Pipeline
# =============================================================================

def load_image(path, label):
    """Load and decode image from file path."""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [CFG.IMG_SIZE, CFG.IMG_SIZE])
    img = tf.cast(img, tf.float32)
    return img, label


def augment_train(image, label):
    """Apply augmentation pipeline for training."""
    image = augment_image(image)
    # Apply cutout with 50% probability
    image = tf.cond(
        tf.random.uniform([]) > 0.5,
        lambda: cutout(image),
        lambda: image
    )
    return image, label


def make_dataset(paths, labels, training=False, batch_size=CFG.BATCH_SIZE):
    """Build tf.data pipeline with optional augmentation."""
    paths_t  = tf.constant(paths)
    labels_t = tf.constant(labels, dtype=tf.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths_t, labels_t))

    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=CFG.SEED)

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        ds = ds.map(augment_train, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# Build datasets
train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds   = make_dataset(val_paths,   val_labels,   training=False)
test_ds  = make_dataset(test_paths,  test_labels,  training=False)

print('Datasets created ✓')
print(f'Train batches : {len(train_ds)}')
print(f'Val batches   : {len(val_ds)}')
print(f'Test batches  : {len(test_ds)}')


# =============================================================================
# CELL 7 — Sample Image Visualization
# =============================================================================

fig, axes = plt.subplots(4, 9, figsize=(20, 10))
axes = axes.flatten()

# Show one sample from each class
for idx, cls in enumerate(CLASS_NAMES):
    cls_dir = Path(CFG.DATA_DIR) / cls
    imgs = list(cls_dir.glob('*.jpg'))[:1]
    if imgs:
        img = cv2.imread(str(imgs[0]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (CFG.IMG_SIZE, CFG.IMG_SIZE))
        axes[idx].imshow(img)
        axes[idx].set_title(cls, fontweight='bold')
        axes[idx].axis('off')

plt.suptitle('Sample Images — One per Class', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{CFG.OUTPUT_DIR}/sample_images.png', dpi=120)
plt.show()


# =============================================================================
# CELL 8 — Model Architecture
# =============================================================================

def build_model(num_classes=CFG.NUM_CLASSES, img_size=CFG.IMG_SIZE):
    """
    Build EfficientNetV2B3 model with custom classification head.

    Architecture:
      Input (128x128x3)
        → EfficientNetV2B3 backbone (pretrained on ImageNet, frozen)
        → GlobalAveragePooling2D
        → GlobalMaxPooling2D
        → Concatenate [avg + max] → richer feature representation
        → Dense(512, relu) → BatchNorm → Dropout(0.35)
        → Dense(256, relu) → BatchNorm → Dropout(0.35)
        → Dense(36, softmax) → class probabilities
    """
    inputs = layers.Input(shape=(img_size, img_size, 3), name='input_image')

    # Preprocessing built into model (scales 0-255 → normalized)
    # This means the app can pass raw 0-255 pixel values
    x = tf.keras.applications.efficientnet_v2.preprocess_input(inputs)

    # EfficientNetV2B3 backbone — pretrained ImageNet weights
    # include_top=False removes the original classifier head
    backbone = EfficientNetV2B3(
        include_top=False,
        weights='imagenet',
        input_tensor=x,
        include_preprocessing=False  # we handle preprocessing above
    )
    backbone.trainable = False  # freeze during Phase 1

    # Dual pooling — captures both average and peak activations
    avg_pool = layers.GlobalAveragePooling2D()(backbone.output)
    max_pool = layers.GlobalMaxPooling2D()(backbone.output)
    x = layers.Concatenate()([avg_pool, max_pool])

    # Classification head
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(CFG.WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(CFG.DROPOUT)(x)

    x = layers.Dense(256, kernel_regularizer=regularizers.l2(CFG.WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(CFG.DROPOUT)(x)

    # Output — float32 for numerical stability with mixed precision
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name='GestureNet')
    return model, backbone


model, backbone = build_model()
model.summary()
print(f'\nTotal parameters     : {model.count_params():,}')
print(f'Trainable parameters : {sum([tf.size(v).numpy() for v in model.trainable_variables]):,}')


# =============================================================================
# CELL 9 — Learning Rate Schedule
# =============================================================================

def cosine_schedule_with_warmup(epoch, total_epochs, lr_max, warmup_epochs=3):
    """
    Cosine annealing with linear warmup.
    - Warmup: LR linearly increases from 0 to lr_max over warmup_epochs
    - Then: LR follows cosine curve down to lr_max/100
    """
    if epoch < warmup_epochs:
        return lr_max * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return lr_max * 0.5 * (1 + math.cos(math.pi * progress))


# =============================================================================
# CELL 10 — Phase 1 Training (Head Only)
# =============================================================================
#
# Phase 1: Backbone (EfficientNetV2B3) is FROZEN.
# Only the custom classification head (Dense layers) are trained.
# This is fast and establishes good initial weights for the head.
# =============================================================================

print('=' * 60)
print('PHASE 1 — Training classification head (backbone frozen)')
print('=' * 60)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=CFG.LR_HEAD),
    loss=keras.losses.SparseCategoricalCrossentropy(
        label_smoothing=CFG.LABEL_SMOOTHING),
    metrics=['accuracy']
)

# Callbacks
phase1_callbacks = [
    # Save best model by validation accuracy
    callbacks.ModelCheckpoint(
        CFG.MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    # Early stopping — stop if val_accuracy doesn't improve for 5 epochs
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    # Dynamic learning rate adjustment
    callbacks.LearningRateScheduler(
        lambda epoch: cosine_schedule_with_warmup(
            epoch, CFG.EPOCHS_HEAD, CFG.LR_HEAD, warmup_epochs=2),
        verbose=0
    ),
]

history_phase1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=CFG.EPOCHS_HEAD,
    callbacks=phase1_callbacks,
    verbose=1
)

print(f'\nPhase 1 complete.')
print(f'Best val accuracy : {max(history_phase1.history["val_accuracy"]):.4f}')

# Emergency save in case of session crash
model.save(CFG.MODEL_PATH)
print(f'Model saved to {CFG.MODEL_PATH}')


# =============================================================================
# CELL 11 — Phase 2 Training (Full Fine-Tuning)
# =============================================================================
#
# Phase 2: Unfreeze backbone from layer UNFREEZE_FROM onwards.
# Train with much lower learning rate to fine-tune without destroying
# the pretrained ImageNet weights.
# =============================================================================

print('=' * 60)
print(f'PHASE 2 — Fine-tuning from layer {CFG.UNFREEZE_FROM}')
print('=' * 60)

# Unfreeze backbone layers from UNFREEZE_FROM onwards
backbone.trainable = True
for layer in backbone.layers[:CFG.UNFREEZE_FROM]:
    layer.trainable = False

trainable_count = sum(1 for l in backbone.layers if l.trainable)
print(f'Trainable backbone layers : {trainable_count} / {len(backbone.layers)}')

# Recompile with lower learning rate and AdamW optimizer
try:
    optimizer = keras.optimizers.AdamW(
        learning_rate=CFG.LR_FINETUNE,
        weight_decay=CFG.WEIGHT_DECAY
    )
except AttributeError:
    # Fallback for older TF versions
    optimizer = keras.optimizers.Adam(learning_rate=CFG.LR_FINETUNE)
    print('AdamW not available, using Adam')

model.compile(
    optimizer=optimizer,
    loss=keras.losses.SparseCategoricalCrossentropy(
        label_smoothing=CFG.LABEL_SMOOTHING),
    metrics=['accuracy']
)

phase2_callbacks = [
    callbacks.ModelCheckpoint(
        CFG.MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.LearningRateScheduler(
        lambda epoch: cosine_schedule_with_warmup(
            epoch, CFG.EPOCHS_FINETUNE, CFG.LR_FINETUNE, warmup_epochs=3),
        verbose=0
    ),
]

history_phase2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=CFG.EPOCHS_FINETUNE,
    callbacks=phase2_callbacks,
    verbose=1
)

print(f'\nPhase 2 complete.')
print(f'Best val accuracy : {max(history_phase2.history["val_accuracy"]):.4f}')

# Final save
model.save(CFG.MODEL_PATH)
print(f'Model saved to {CFG.MODEL_PATH}')


# =============================================================================
# CELL 12 — Training Curves
# =============================================================================

# Combine Phase 1 + Phase 2 history for full training plot
def combine_histories(h1, h2):
    combined = {}
    for key in h1.history:
        combined[key] = h1.history[key] + h2.history[key]
    return combined

full_history = combine_histories(history_phase1, history_phase2)
epochs_range = range(1, len(full_history['accuracy']) + 1)
phase1_end   = len(history_phase1.history['accuracy'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Accuracy plot
ax1.plot(epochs_range, full_history['accuracy'],     label='Train Accuracy', color='#4f9cf9')
ax1.plot(epochs_range, full_history['val_accuracy'], label='Val Accuracy',   color='#22c55e')
ax1.axvline(x=phase1_end, color='orange', linestyle='--', label='Fine-tune start')
ax1.set_title('Model Accuracy', fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Loss plot
ax2.plot(epochs_range, full_history['loss'],     label='Train Loss', color='#ef4444')
ax2.plot(epochs_range, full_history['val_loss'], label='Val Loss',   color='#f59e0b')
ax2.axvline(x=phase1_end, color='orange', linestyle='--', label='Fine-tune start')
ax2.set_title('Model Loss', fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle('Training Curves — Phase 1 (Head) + Phase 2 (Fine-tune)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{CFG.OUTPUT_DIR}/training_curves.png', dpi=150)
plt.show()


# =============================================================================
# CELL 13 — Evaluation on Test Set
# =============================================================================

print('Evaluating on test set...')
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f'\nTest Accuracy : {test_acc*100:.2f}%')
print(f'Test Loss     : {test_loss:.4f}')

# Top-3 accuracy
top3_metric = keras.metrics.SparseTopKCategoricalAccuracy(k=3)
for images, labels in test_ds:
    preds = model(images, training=False)
    top3_metric.update_state(labels, preds)
print(f'Top-3 Accuracy: {top3_metric.result().numpy()*100:.2f}%')


# =============================================================================
# CELL 14 — Classification Report & Confusion Matrix
# =============================================================================

print('Generating predictions for classification report...')

y_true, y_pred = [], []
for images, labels in test_ds:
    preds  = model(images, training=False)
    y_pred.extend(np.argmax(preds.numpy(), axis=1))
    y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Classification report
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
print('\nClassification Report:')
print(report)

# Save report to file
with open(f'{CFG.OUTPUT_DIR}/classification_report.txt', 'w') as f:
    f.write(f'Test Accuracy : {test_acc*100:.2f}%\n\n')
    f.write(report)

# Confusion matrix heatmap
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(18, 16))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_title(f'Confusion Matrix — Test Accuracy: {test_acc*100:.2f}%', fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
plt.tight_layout()
plt.savefig(f'{CFG.OUTPUT_DIR}/confusion_matrix.png', dpi=120)
plt.show()


# =============================================================================
# CELL 15 — Per-Class Accuracy Bar Chart
# =============================================================================

per_class_acc = cm.diagonal() / cm.sum(axis=1)

fig, ax = plt.subplots(figsize=(16, 5))
colors = ['#22c55e' if a >= 0.95 else '#f59e0b' if a >= 0.90 else '#ef4444'
          for a in per_class_acc]
bars = ax.bar(CLASS_NAMES, per_class_acc * 100, color=colors)
ax.set_ylim(80, 101)
ax.set_title('Per-Class Accuracy', fontweight='bold', fontsize=13)
ax.set_xlabel('Class')
ax.set_ylabel('Accuracy (%)')
ax.axhline(y=95, color='gray', linestyle='--', alpha=0.5, label='95% threshold')
ax.legend()

# Add value labels on bars
for bar, acc in zip(bars, per_class_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{acc*100:.1f}', ha='center', va='bottom', fontsize=7)

plt.tight_layout()
plt.savefig(f'{CFG.OUTPUT_DIR}/per_class_accuracy.png', dpi=120)
plt.show()


# =============================================================================
# CELL 16 — Export to TFLite (for Desktop App)
# =============================================================================
#
# Converts the Keras model to TFLite format for faster CPU inference.
# SELECT_TF_OPS is needed because EfficientNetV2B3 uses some operations
# (like Swish activation) that aren't natively supported in TFLite.
# =============================================================================

print('Exporting to TFLite...')

# Load best saved model
best_model = keras.models.load_model(CFG.MODEL_PATH)

# Define fixed input signature (avoids dynamic batch size issues)
@tf.function(input_signature=[tf.TensorSpec(shape=[1, CFG.IMG_SIZE, CFG.IMG_SIZE, 3],
                                             dtype=tf.float32)])
def serving_fn(x):
    return best_model(x, training=False)

converter = tf.lite.TFLiteConverter.from_concrete_functions(
    [serving_fn.get_concrete_function()], best_model
)

# Optimizations
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]  # float16 quantization

# Allow TF ops for unsupported operations
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]

tflite_model = converter.convert()

tflite_path = f'{CFG.OUTPUT_DIR}/gesture_model.tflite'
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

size_mb = os.path.getsize(tflite_path) / 1e6
print(f'TFLite saved: {tflite_path} ({size_mb:.1f} MB)')

# Verify TFLite output shape
interp = tf.lite.Interpreter(model_path=tflite_path)
interp.allocate_tensors()
inp_details = interp.get_input_details()
out_details = interp.get_output_details()
print(f'Input shape  : {inp_details[0]["shape"]}   — should be [1, 128, 128, 3]')
print(f'Output shape : {out_details[0]["shape"]}   — should be [1, 36]')


# =============================================================================
# CELL 17 — Save Label Map & Final Summary
# =============================================================================

# Save label map — maps class index to class name
label_map = {i: name for i, name in enumerate(CLASS_NAMES)}
label_map_path = f'{CFG.OUTPUT_DIR}/label_map.json'
with open(label_map_path, 'w') as f:
    json.dump(label_map, f, indent=2)
print(f'Label map saved: {label_map_path}')

# Final summary
print("""
╔══════════════════════════════════════════════════════════════╗
║     AI HAND GESTURE RECOGNITION — TRAINING COMPLETE         ║
╠══════════════════════════════════════════════════════════════╣
║  Architecture  : EfficientNetV2B3 + Custom Head             ║
║  Head          : GlobalAvg + GlobalMax → Dense 512 → 256    ║
║  Dataset       : Kaggle Hand Sign (original_images/)        ║
║  Classes       : 36  (A-Z + 0-9)                            ║
║  Training imgs : 28,800   Val: 3,600   Test: 3,600          ║
║  Augmentation  : Flip, Brightness, Contrast, Cutout         ║
║  Regularization: Label smoothing 0.05, Dropout 0.35, L2     ║
║  LR Schedule   : Cosine decay + warmup (both phases)        ║
║  Fine-tune     : From layer 80                              ║
╠══════════════════════════════════════════════════════════════╣
║  Output files:                                               ║
║   best_gesture_model.keras   — full Keras model             ║
║   gesture_model.tflite       — optimized for app (float16)  ║
║   label_map.json             — {index: class} mapping       ║
║   confusion_matrix.png       — per-class heatmap            ║
║   training_curves.png        — loss/accuracy plots          ║
║   per_class_accuracy.png     — bar chart per class          ║
║   classification_report.txt  — precision/recall/F1          ║
╚══════════════════════════════════════════════════════════════╝
""")

print('Files in output:')
for fname in sorted(os.listdir(CFG.OUTPUT_DIR)):
    fpath = f'{CFG.OUTPUT_DIR}/{fname}'
    if os.path.isfile(fpath):
        size = os.path.getsize(fpath) / 1e6
        print(f'  {fname:<45} {size:.2f} MB')
