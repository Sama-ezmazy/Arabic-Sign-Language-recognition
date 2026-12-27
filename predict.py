import os
import argparse
# pyrefly: ignore [missing-import]
import numpy as np
import tensorflow as tf
from typing import Tuple, List

from config import config
from utils.data_loader import DataLoader
from utils.feature_extractor import MediaPipeFeatureExtractor
from utils.normalizer import LandmarkNormalizer

def predict_video(
    video_path: str,
    model_path: str = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME),
    encoder_path: str = os.path.join(config.MODELS_DIR, config.ENCODER_FILENAME),
    top_k: int = 3,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """Runs inference on a video file and predicts top sign language word matches."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video file not found: {video_path}")

    # Load model and label encoder
    model = tf.keras.models.load_model(model_path)
    label_encoder = DataLoader.load_label_encoder(encoder_path)

    # Extract & normalize landmarks
    extractor = MediaPipeFeatureExtractor(static_image_mode=False)
    raw_sequence = extractor.extract_landmarks_from_video(video_path, target_fps=config.TARGET_FPS)
    extractor.close()

    norm_sequence = LandmarkNormalizer.normalize_sequence(raw_sequence, target_length=config.SEQUENCE_LENGTH)

    # Model input shape: (1, 30, 258)
    input_tensor = np.expand_dims(norm_sequence, axis=0)

    # Predict
    probabilities = model.predict(input_tensor, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        class_name = label_encoder.inverse_transform([idx])[0]
        prob = float(probabilities[idx])
        results.append((class_name, prob))

    top_class, top_prob = results[0]
    return top_class, top_prob, results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Sign Language Word from Video")
    parser.add_argument("--video", type=str, required=True, help="Path to input MP4 video file")
    parser.add_argument("--top_k", type=int, default=3, help="Top K predictions to output")
    args = parser.parse_args()

    top_word, confidence, top_matches = predict_video(args.video, top_k=args.top_k)

    print("\n" + "=" * 50)
    print("           SIGN LANGUAGE PREDICTION RESULT        ")
    print("=" * 50)
    print(f"Top Prediction : {top_word.upper()}")
    print(f"Confidence     : {confidence * 100:.2f}%\n")
    print("Top Matches:")
    for rank, (word, prob) in enumerate(top_matches, 1):
        print(f"  {rank}. {word:<20} {prob * 100:6.2f}%")
    print("=" * 50 + "\n")
