import os
from dataclasses import dataclass, field
from typing import List, Tuple

@dataclass
class Config:
    """Centralized configuration parameters for Sign Language Recognition pipeline."""

    # Paths
    BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
    RAW_DATASET_DIR: str = field(init=False)
    EXTRACTED_LANDMARKS_DIR: str = field(init=False)
    MODELS_DIR: str = field(init=False)
    LOGS_DIR: str = field(init=False)

    # Feature dimensions
    POSE_LANDMARKS_COUNT: int = 33
    POSE_DIM: int = 33 * 4  # (x, y, z, visibility) = 132
    HAND_LANDMARKS_COUNT: int = 21
    HAND_DIM: int = 21 * 3  # (x, y, z) = 63
    NUM_HANDS: int = 2
    FEATURE_DIM: int = 63  # 21 Hand Landmarks * 3 coords

    # Sequence configuration
    SEQUENCE_LENGTH: int = 30  # Standard sequence length in frames
    MIN_SEQUENCE_LENGTH: int = 5  # Filter clips shorter than this
    TARGET_FPS: int = 30

    # Dataset split
    VAL_SPLIT: float = 0.15
    TEST_SPLIT: float = 0.15
    RANDOM_SEED: int = 42

    # Model Training Hyperparameters
    BATCH_SIZE: int = 32
    EPOCHS: int = 80
    LEARNING_RATE: float = 0.001
    DROPOUT_RATE: float = 0.4
    LSTM_UNITS_1: int = 128
    LSTM_UNITS_2: int = 64
    ATTENTION_HEADS: int = 4
    ATTENTION_KEY_DIM: int = 64

    # Real-Time Webcam
    WEBCAM_INDEX: int = 0
    CONFIDENCE_THRESHOLD: float = 0.60
    SMOOTHING_WINDOW: int = 5
    BASE_MODEL_FILENAME: str = "best_model.keras"  # Written by train.py, read by finetune.py
    MODEL_FILENAME: str = "best_model_finetuned.keras"  # Used by webcam.py, predict.py and evaluate.py
    ENCODER_FILENAME: str = "label_encoder.pkl"

    def __post_init__(self):
        # Detect actual dataset path
        candidate_paths = [
            os.path.join(self.BASE_DIR, "kArSL"),
            os.path.join(self.BASE_DIR, "dataset - rebirth", "dataset - rebirth"),
            os.path.join(self.BASE_DIR, "dataset - rebirth"),
            os.path.join(self.BASE_DIR, "dataset"),
        ]
        self.RAW_DATASET_DIR = candidate_paths[0]
        for path in candidate_paths:
            if os.path.exists(path) and len(os.listdir(path)) > 0:
                self.RAW_DATASET_DIR = path
                break

        self.EXTRACTED_LANDMARKS_DIR = os.path.join(self.BASE_DIR, "extracted_landmarks")
        self.MODELS_DIR = os.path.join(self.BASE_DIR, "models")
        self.LOGS_DIR = os.path.join(self.MODELS_DIR, "logs")

        # Create directories if they don't exist
        os.makedirs(self.EXTRACTED_LANDMARKS_DIR, exist_ok=True)
        os.makedirs(self.MODELS_DIR, exist_ok=True)
        os.makedirs(self.LOGS_DIR, exist_ok=True)

# Instantiated default configuration
config = Config()
