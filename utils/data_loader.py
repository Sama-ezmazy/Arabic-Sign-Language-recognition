import os
import glob
import pickle
# pyrefly: ignore [missing-import]
import numpy as np
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # يخفي INFO و WARNING
os.environ["GLOG_minloglevel"] = "3"
import tensorflow as tf
from typing import Tuple, List, Dict, Optional, Any
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

class DataLoader:
    """Class to load preprocessed landmark datasets into tf.data.Dataset pipelines."""

    def __init__(self, landmarks_dir: str, sequence_length: int = 30):
        self.landmarks_dir = os.path.abspath(landmarks_dir)
        self.sequence_length = sequence_length
        self.label_encoder = LabelEncoder()

    def discover_sample_files(self) -> Tuple[List[str], List[str]]:
        """Scans extracted landmarks directory for .npy files and corresponding class labels."""
        filepaths = []
        labels = []

        classes = sorted([
            d for d in os.listdir(self.landmarks_dir)
            if os.path.isdir(os.path.join(self.landmarks_dir, d))
        ])

        for c in classes:
            c_dir = os.path.join(self.landmarks_dir, c)
            npy_files = glob.glob(os.path.join(c_dir, "*.npy"))
            for npy_path in npy_files:
                filepaths.append(npy_path)
                labels.append(c)

        if not filepaths:
            raise FileNotFoundError(f"No .npy landmark files found in {self.landmarks_dir}")

        return filepaths, labels

    def prepare_data_splits(
        self, val_split: float = 0.15, test_split: float = 0.15, random_seed: int = 42
    ) -> Dict[str, Any]:
        """Loads all numpy sequences, fits label encoder, and creates stratified train/val/test splits."""
        filepaths, raw_labels = self.discover_sample_files()
        encoded_labels = self.label_encoder.fit_transform(raw_labels)
        num_classes = len(self.label_encoder.classes_)

        X_list = []
        y_list = []

        for fp, label in zip(filepaths, encoded_labels):
            try:
                seq = np.load(fp)
                # Ensure correct sequence length
                if seq.shape[0] != self.sequence_length:
                    from utils.normalizer import LandmarkNormalizer
                    seq = LandmarkNormalizer.resample_sequence(seq, target_length=self.sequence_length)
                X_list.append(seq)
                y_list.append(label)
            except Exception as e:
                print(f"Error loading {fp}: {e}")

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int32)

        # First split train + val vs test
        test_size = test_split
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y
        )

        # Second split train vs val
        val_relative_size = val_split / (1.0 - test_split)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_relative_size, random_state=random_seed, stratify=y_train_val
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "num_classes": num_classes,
            "classes": self.label_encoder.classes_.tolist(),
            "label_encoder": self.label_encoder,
        }

    @staticmethod
    def augment_sequence(sequence: Any, label: Any) -> Tuple[Any, Any]:
        """Applies data augmentation to landmark vectors during training."""
        # 1. Jittering (add small Gaussian noise)
        noise = tf.random.normal(tf.shape(sequence), mean=0.0, stddev=0.01)
        augmented = sequence + noise

        # 2. Random scaling (scale keypoints slightly)
        scale = tf.random.uniform([], minval=0.95, maxval=1.05)
        augmented = augmented * scale

        return augmented, label

    def create_tf_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 32,
        is_training: bool = True,
    ) -> Any:
        """Creates an optimized tf.data.Dataset pipeline."""
        dataset = tf.data.Dataset.from_tensor_slices((X, y))

        if is_training:
            dataset = dataset.shuffle(buffer_size=len(X))
            dataset = dataset.map(self.augment_sequence, num_parallel_calls=tf.data.AUTOTUNE)

        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset

    def save_label_encoder(self, save_path: str):
        """Saves fitted label encoder to disk."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(self.label_encoder, f)

    @staticmethod
    def load_label_encoder(load_path: str) -> LabelEncoder:
        """Loads fitted label encoder from disk."""
        with open(load_path, "rb") as f:
            return pickle.load(f)
