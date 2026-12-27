import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')
import json
import argparse
# pyrefly: ignore [missing-import]
import numpy as np
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers

from config import config
from utils.data_loader import DataLoader
from utils.metrics_visualizer import MetricsVisualizer
from utils.exporter import ModelExporter

def configure_gpu():
    """Configures TensorFlow GPU memory growth if GPU is available."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[INFO] GPU Acceleration active! Found {len(gpus)} GPU(s): {[g.name for g in gpus]}")
        except RuntimeError as e:
            print(f"[WARNING] GPU configuration error: {e}")
    else:
        print("[INFO] No GPU detected. Running training on CPU.")

def build_sign_language_model(
    sequence_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.FEATURE_DIM,
    num_classes: int = 56,
    lstm_units_1: int = config.LSTM_UNITS_1,
    lstm_units_2: int = config.LSTM_UNITS_2,
    dropout_rate: float = config.DROPOUT_RATE,
) -> tf.keras.Model:
    """Builds a state-of-the-art Conv1D + Stacked BiLSTM + Self-Attention Keras Architecture.

    Args:
        sequence_length: Temporal frame count (30).
        feature_dim: Keypoint vector length (63).
        num_classes: Number of target sign categories (56).
        lstm_units_1: Units for 1st BiLSTM layer.
        lstm_units_2: Units for 2nd BiLSTM layer.
        dropout_rate: Dropout rate for regularization.

    Returns:
        Compiled tf.keras.Model
    """
    inputs = layers.Input(shape=(sequence_length, feature_dim), name="input_landmarks")

    # 1. Masking Layer to ignore zero padding
    masked = layers.Masking(mask_value=0.0, name="masking_layer")(inputs)

    # 2. 1D Temporal Convolutional Feature Extractor
    x = layers.Conv1D(filters=128, kernel_size=3, padding="same", name="conv1d_temporal")(masked)
    x = layers.BatchNormalization(name="conv1d_bn")(x)
    x = layers.Activation("mish", name="conv1d_activation")(x)
    x = layers.Dropout(dropout_rate / 2, name="conv1d_dropout")(x)

    # 3. Stacked Bidirectional LSTM Layers
    x = layers.Bidirectional(
        layers.LSTM(lstm_units_1, return_sequences=True, dropout=dropout_rate, kernel_regularizer=regularizers.l2(1e-4)),
        name="bilstm_1"
    )(x)
    x = layers.BatchNormalization(name="bilstm_1_bn")(x)

    x = layers.Bidirectional(
        layers.LSTM(lstm_units_2, return_sequences=True, dropout=dropout_rate),
        name="bilstm_2"
    )(x)
    x = layers.BatchNormalization(name="bilstm_2_bn")(x)

    # 4. Multi-Head Self-Attention Layer
    attention_out = layers.MultiHeadAttention(
        num_heads=config.ATTENTION_HEADS,
        key_dim=config.ATTENTION_KEY_DIM,
        name="self_attention"
    )(query=x, value=x, key=x)
    x = layers.Add(name="attention_residual")([x, attention_out])
    x = layers.LayerNormalization(name="attention_layernorm")(x)

    # 5. Global Temporal Pooling
    avg_pool = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    max_pool = layers.GlobalMaxPooling1D(name="global_max_pool")(x)
    x = layers.Concatenate(name="pool_concat")([avg_pool, max_pool])

    # 6. Dense Classification Head
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4), name="fc_1")(x)
    x = layers.BatchNormalization(name="fc_1_bn")(x)
    x = layers.Activation("mish", name="fc_1_activation")(x)
    x = layers.Dropout(dropout_rate, name="fc_1_dropout")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="SignLanguageClassifier")
    return model

def train_pipeline(
    landmarks_dir: str = config.EXTRACTED_LANDMARKS_DIR,
    models_dir: str = config.MODELS_DIR,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
):
    """Main training orchestration function."""
    configure_gpu()

    print("=" * 60)
    print("        SIGN LANGUAGE RECOGNITION TRAINING PIPELINE      ")
    print("=" * 60)

    # 1. Load Data Splits
    loader = DataLoader(landmarks_dir, sequence_length=config.SEQUENCE_LENGTH)
    data = loader.prepare_data_splits(
        val_split=config.VAL_SPLIT, test_split=config.TEST_SPLIT, random_seed=config.RANDOM_SEED
    )

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    num_classes = data["num_classes"]
    classes = data["classes"]

    print(f"Data Splits Loaded:")
    print(f"  Train Samples      : {len(X_train)} (shape: {X_train.shape})")
    print(f"  Validation Samples : {len(X_val)} (shape: {X_val.shape})")
    print(f"  Test Samples       : {len(X_test)} (shape: {X_test.shape})")
    print(f"  Classes Count      : {num_classes}")

    # Save Label Encoder
    encoder_path = os.path.join(models_dir, config.ENCODER_FILENAME)
    loader.save_label_encoder(encoder_path)
    print(f"Saved Label Encoder  : {encoder_path}")

    # Create tf.data Pipelines
    train_ds = loader.create_tf_dataset(X_train, y_train, batch_size=batch_size, is_training=True)
    val_ds = loader.create_tf_dataset(X_val, y_val, batch_size=batch_size, is_training=False)
    test_ds = loader.create_tf_dataset(X_test, y_test, batch_size=batch_size, is_training=False)

    # 2. Build & Compile Model
    model = build_sign_language_model(
        sequence_length=config.SEQUENCE_LENGTH,
        feature_dim=config.FEATURE_DIM,
        num_classes=num_classes,
    )

    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # 3. Configure Callbacks
    model_save_path = os.path.join(models_dir, config.BASE_MODEL_FILENAME)
    log_dir = os.path.join(config.LOGS_DIR)

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=0,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=0,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=0,
        ),
        callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
        ),
    ]

    # 3.5. Compute Class Weights for Important Words
    important_keywords = ["السلام عليكم", "و رحمة الله و بركاته", "اسمي", "عمري", "انا", "عامل ايه", "20"]
    class_weight_dict = {}
    print("\nConfiguring Class Weights:")
    for i, cls_name in enumerate(classes):
        cls_str = str(cls_name)
        is_important = cls_str in important_keywords

        if is_important:
            class_weight_dict[i] = 5.0
            print(f"  [+] Boosted weight (5.0) for: {cls_name}")
        else:
            class_weight_dict[i] = 1.0

    # 4. Train Model
    print(f"\nStarting model training for up to {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=cb_list,
        class_weight=class_weight_dict,
    )

    # 5. Evaluate Model on Test Set
    print("\n" + "=" * 60)
    print("                EVALUATING ON TEST SET                ")
    print("=" * 60)

    # Load best saved model
    best_model = models.load_model(model_save_path)
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=0)
    print(f"Test Accuracy : {test_acc * 100:.2f}%")
    print(f"Test Loss     : {test_loss:.4f}")

    y_pred_probs = best_model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Visualizations & Metric Reports
    visualizer = MetricsVisualizer(output_dir=os.path.join(models_dir, "metrics"))
    visualizer.plot_training_history(history.history, save_filename="training_curves.png")
    visualizer.plot_confusion_matrix(y_test, y_pred, classes=classes, save_filename="confusion_matrix.png")
    metrics_summary = visualizer.generate_classification_report(
        y_test, y_pred, classes=classes, save_filename="classification_report.json"
    )

    # Save history dict
    history_file = os.path.join(models_dir, "training_history.json")
    with open(history_file, "w") as f:
        json.dump({k: [float(val) for val in v] for k, v in history.history.items()}, f, indent=4)

    # 6. Export to TFLite & ONNX
    print("\nExporting model formats for production deployment...")
    tflite_path = os.path.join(models_dir, "best_model.tflite")
    ModelExporter.export_to_tflite(model_save_path, tflite_path)

    onnx_path = os.path.join(models_dir, "best_model.onnx")
    ModelExporter.export_to_onnx(model_save_path, onnx_path)

    print("=" * 60)
    print("            TRAINING PIPELINE COMPLETE!             ")
    print(f"Saved Keras Model : {model_save_path}")
    print(f"Saved Encoder     : {encoder_path}")
    print(f"Test Accuracy     : {test_acc * 100:.2f}%")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sign Language Recognition Model.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Learning rate")
    args = parser.parse_args()

    train_pipeline(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)