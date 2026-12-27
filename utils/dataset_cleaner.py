import os
import glob
import logging
from typing import Dict, List, Tuple, Any, Optional
import cv2
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class DatasetCleaner:
    """Class to inspect, audit, clean, and analyze video dataset structure."""

    SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    SUPPORTED_NPY_EXTS = {".npy"}

    def __init__(self, dataset_dir: str):
        self.dataset_dir = os.path.abspath(dataset_dir)
        if not os.path.exists(self.dataset_dir):
            raise FileNotFoundError(f"Dataset directory '{self.dataset_dir}' does not exist.")

    def detect_dataset_type(self) -> str:
        """Detects whether dataset contains videos, images, or pre-extracted landmark numpy files."""
        for root, _, files in os.walk(self.dataset_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in self.SUPPORTED_VIDEO_EXTS:
                    return "video"
                elif ext in self.SUPPORTED_NPY_EXTS:
                    return "landmark_npy"
                elif ext in self.SUPPORTED_IMAGE_EXTS:
                    return "image"
        raise ValueError(f"No valid video, image, or .npy landmark files found in {self.dataset_dir}")

    def _load_karsl_labels(self) -> Dict[str, str]:
        """Loads KArSL Excel label mapping if present."""
        excel_candidates = [
            os.path.join(self.dataset_dir, "KARSL-502_Labels.xlsx"),
            os.path.join(self.dataset_dir, "..", "KARSL-502_Labels.xlsx"),
        ]
        labels_map = {}
        for excel_path in excel_candidates:
            if os.path.exists(excel_path):
                try:
                    df = pd.read_excel(excel_path)
                    for _, row in df.iterrows():
                        sid = f"{int(row['SignID']):04d}"
                        arb = str(row['Sign-Arabic']).strip()
                        # Sanitize label by replacing invalid characters for Windows paths
                        import re
                        arb = re.sub(r'[\\/*?:"<>|]', '-', arb)
                        labels_map[sid] = arb
                    logger.info(f"Loaded {len(labels_map)} KArSL labels from {excel_path}")
                    break
                except Exception as e:
                    logger.warning(f"Could not parse KArSL excel sheet: {e}")
        return labels_map

    def audit_dataset(self) -> Dict[str, Any]:
        """Audits entire dataset, detecting corrupted files, class balances, and video statistics."""
        data_type = self.detect_dataset_type()
        labels_map = self._load_karsl_labels()

        valid_samples: List[Dict[str, Any]] = []
        corrupted_files: List[str] = []
        class_counts: Dict[str, int] = {}
        frame_counts: List[int] = []
        durations_sec: List[float] = []
        resolutions: set = set()

        logger.info(f"Auditing dataset of type '{data_type}'...")

        # Recursively collect all video files
        all_video_paths = []
        for root, _, files in os.walk(self.dataset_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in self.SUPPORTED_VIDEO_EXTS:
                    all_video_paths.append(os.path.join(root, file))

        for filepath in all_video_paths:
            entry = os.path.basename(filepath)
            parent_dir = os.path.basename(os.path.dirname(filepath))

            # Determine class name (mapped via Excel if KArSL numeric dir, else dir name)
            class_name = labels_map.get(parent_dir, parent_dir)

            if class_name not in class_counts:
                class_counts[class_name] = 0

            if os.path.getsize(filepath) == 0:
                corrupted_files.append(filepath)
                continue

            cap = cv2.VideoCapture(filepath)
            if not cap.isOpened():
                corrupted_files.append(filepath)
                cap.release()
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            if total_frames <= 0 or width <= 0 or height <= 0:
                corrupted_files.append(filepath)
                continue

            duration = total_frames / fps if fps and fps > 0 else 0.0

            sample_info = {
                "filepath": filepath,
                "filename": entry,
                "class_name": class_name,
                "num_frames": total_frames,
                "width": width,
                "height": height,
                "fps": fps,
                "duration_sec": duration,
            }

            valid_samples.append(sample_info)
            class_counts[class_name] += 1
            frame_counts.append(total_frames)
            durations_sec.append(duration)
            resolutions.add((width, height))

        classes = sorted(list(class_counts.keys()))

        stats = {
            "dataset_type": data_type,
            "num_classes": len(classes),
            "classes": classes,
            "total_valid_samples": len(valid_samples),
            "total_corrupted_samples": len(corrupted_files),
            "corrupted_files": corrupted_files,
            "class_counts": class_counts,
            "min_frames": min(frame_counts) if frame_counts else 0,
            "max_frames": max(frame_counts) if frame_counts else 0,
            "mean_frames": float(np.mean(frame_counts)) if frame_counts else 0.0,
            "median_frames": float(np.median(frame_counts)) if frame_counts else 0.0,
            "resolutions": [list(r) for r in resolutions],
            "valid_samples": valid_samples,
        }

        logger.info(
            f"Dataset Audit Complete! Valid Videos: {len(valid_samples)}, "
            f"Corrupted Videos: {len(corrupted_files)}, Classes: {len(classes)}"
        )
        return stats
