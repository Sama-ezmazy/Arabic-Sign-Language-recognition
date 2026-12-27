import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, optimizers
import joblib

# =========================
# PATHS
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_model.keras"
)

ENCODER_PATH = os.path.join(
    BASE_DIR, "models", "label_encoder.pkl"
)

LANDMARKS_DIR = os.path.join(
    BASE_DIR, "extracted_landmarks", "السلام عليكم"
)

OUTPUT_MODEL = os.path.join(
    BASE_DIR, "models", "best_model_finetuned.keras"
)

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

encoder = joblib.load(ENCODER_PATH)

classes = list(encoder.classes_)

if "السلام عليكم" not in classes:
    raise ValueError(
        '"السلام عليكم" is not present in the old label encoder!'
    )

class_id = classes.index("السلام عليكم")

print(f'Class: السلام عليكم')
print(f'Class ID: {class_id}')

# =========================
# LOAD LANDMARKS
# =========================

X = []

files = [
    f for f in os.listdir(LANDMARKS_DIR)
    if f.lower().endswith(".npy")
]

print(f"Found {len(files)} landmark files.")

for filename in files:

    path = os.path.join(LANDMARKS_DIR, filename)

    sequence = np.load(path)

    if sequence.shape != (30, 63):
        print(
            f"[WARNING] Skipping {filename} "
            f"because shape is {sequence.shape}"
        )
        continue

    X.append(sequence)

if len(X) == 0:
    raise ValueError("No valid landmark samples found.")

X = np.array(X, dtype=np.float32)

# Same label for all samples
y = np.full(
    shape=(len(X),),
    fill_value=class_id,
    dtype=np.int32
)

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