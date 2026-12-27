import os
import argparse
# pyrefly: ignore [missing-import]
import numpy as np
import tensorflow as tf

from config import config
from utils.data_loader import DataLoader
from utils.metrics_visualizer import MetricsVisualizer

def evaluate_model(
    model_path: str = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME),
    encoder_path: str = os.path.join(config.MODELS_DIR, config.ENCODER_FILENAME),
    landmarks_dir: str = config.EXTRACTED_LANDMARKS_DIR,
    output_metrics_dir: str = os.path.join(config.MODELS_DIR, "metrics"),
):
    """Evaluates a trained Sign Language Recognition model on the test dataset split."""
    print("=" * 60)
    print("        SIGN LANGUAGE RECOGNITION EVALUATION SCRIPT      ")
    print("=" * 60)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}. Train the model first!")

    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Encoder file not found at: {encoder_path}. Train the model first!")

    # 1. Load Data
    loader = DataLoader(landmarks_dir, sequence_length=config.SEQUENCE_LENGTH)
    data = loader.prepare_data_splits(
        val_split=config.VAL_SPLIT, test_split=config.TEST_SPLIT, random_seed=config.RANDOM_SEED
    )
    X_test, y_test = data["X_test"], data["y_test"]
    classes = data["classes"]

    print(f"Loaded Test Split: {len(X_test)} samples across {len(classes)} classes.")

    # 2. Load Model
    print(f"Loading model from: {model_path}...")
    model = tf.keras.models.load_model(model_path)

    # 3. Predict & Compute Metrics
    y_pred_probs = model.predict(X_test, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 4. Generate Reports and Visualizations
    visualizer = MetricsVisualizer(output_dir=output_metrics_dir)
    visualizer.plot_confusion_matrix(y_test, y_pred, classes=classes, save_filename="test_confusion_matrix.png")
    summary = visualizer.generate_classification_report(
        y_test, y_pred, classes=classes, save_filename="test_classification_report.json"
    )

    acc = np.mean(y_test == y_pred)
    print("=" * 60)
    print(f"FINAL TEST ACCURACY : {acc * 100:.2f}%")
    print(f"WEIGHTED F1 SCORE   : {summary['weighted_f1']:.4f}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Sign Language Model")
    parser.add_argument("--model", type=str, default=os.path.join(config.MODELS_DIR, config.MODEL_FILENAME))
    parser.add_argument("--encoder", type=str, default=os.path.join(config.MODELS_DIR, config.ENCODER_FILENAME))
    args = parser.parse_args()

    evaluate_model(model_path=args.model, encoder_path=args.encoder)
