import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, optimizers

from config import config
from utils.data_loader import DataLoader

# =========================
# PATHS
# =========================

MODEL_PATH = os.path.join(config.MODELS_DIR, config.BASE_MODEL_FILENAME)
ENCODER_PATH = os.path.join(config.MODELS_DIR, config.ENCODER_FILENAME)
OUTPUT_MODEL = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME)

TARGET_CLASS = "السلام عليكم"

# =========================
# SETTINGS
# =========================

EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 1e-5

# =========================
# LOAD MODEL
# =========================

print("Loading model...")

model = models.load_model(MODEL_PATH)

print("Model loaded successfully.")

# =========================
# LOAD LABEL ENCODER
# =========================

encoder = DataLoader.load_label_encoder(ENCODER_PATH)

classes = list(encoder.classes_)

if model.output_shape[-1] != len(classes):
    raise ValueError(
        f"The model has {model.output_shape[-1]} outputs but the label encoder "
        f"has {len(classes)} classes. Re-run train.py."
    )

if TARGET_CLASS not in classes:
    raise ValueError(
        f'"{TARGET_CLASS}" is not present in the label encoder!'
    )

class_id = classes.index(TARGET_CLASS)

print(f"Class: {TARGET_CLASS}")
print(f"Class ID: {class_id}")

# =========================
# LOAD LANDMARKS
# =========================

# Same split as train.py / evaluate.py, using only the training part, so the
# test samples stay unseen.
data = DataLoader(
    config.EXTRACTED_LANDMARKS_DIR, sequence_length=config.SEQUENCE_LENGTH
).prepare_data_splits(
    val_split=config.VAL_SPLIT, test_split=config.TEST_SPLIT, random_seed=config.RANDOM_SEED
)

if data["classes"] != [str(c) for c in classes]:
    raise ValueError("Landmark classes don't match the label encoder. Re-run train.py.")

mask = data["y_train"] == class_id
X, y = data["X_train"][mask], data["y_train"][mask]

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# =========================
# DATASET
# =========================

dataset = tf.data.Dataset.from_tensor_slices((X, y))

dataset = dataset.shuffle(
    buffer_size=len(X),
    reshuffle_each_iteration=True
)

dataset = dataset.batch(BATCH_SIZE)

# =========================
# FINE-TUNING
# =========================

optimizer = optimizers.Adam(
    learning_rate=LEARNING_RATE
)

model.compile(
    optimizer=optimizer,
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nStarting fine-tuning...")

model.fit(
    dataset,
    epochs=EPOCHS,
    verbose=1
)

# =========================
# SAVE
# =========================

model.save(OUTPUT_MODEL)

print("\nFine-tuning complete!")
print(f"Saved model to:")
print(OUTPUT_MODEL)