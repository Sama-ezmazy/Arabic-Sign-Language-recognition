import os
os.environ['GLOG_minloglevel'] = '2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import sys
import glob
import time
import argparse
# pyrefly: ignore [missing-import]
import numpy as np
from tqdm import tqdm
from typing import Tuple, Dict, List, Any
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import config
from utils.dataset_cleaner import DatasetCleaner
from utils.feature_extractor import MediaPipeFeatureExtractor
from utils.normalizer import LandmarkNormalizer

def process_single_video(args_tuple) -> Tuple[bool, str, str]:
    """Worker function to process a single video file into a normalized landmark .npy file.

    Args:
        args_tuple: Tuple of (video_info_dict, output_dir, sequence_length, target_fps, overwrite)

    Returns:
        Tuple of (success_boolean, sample_id, error_message)
    """
    sample_info, output_dir, sequence_length, target_fps, overwrite = args_tuple
    video_path = sample_info["filepath"]
    class_name = sample_info["class_name"]
    filename = sample_info["filename"]
    base_name = os.path.splitext(filename)[0]
    
    import hashlib
    path_hash = hashlib.md5(video_path.encode('utf-8')).hexdigest()[:6]

    class_out_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_out_dir, exist_ok=True)
    out_npy_path = os.path.join(class_out_dir, f"{base_name}_{path_hash}.npy")

    if os.path.exists(out_npy_path) and not overwrite and os.path.getsize(out_npy_path) > 0:
        return True, base_name, "Skipped (already exists)"

    try:
        extractor = MediaPipeFeatureExtractor(static_image_mode=False)
        raw_sequence = extractor.extract_landmarks_from_video(video_path, target_fps=target_fps)
        extractor.close()

        if raw_sequence.shape[0] == 0:
            return False, base_name, "Empty sequence extracted"

        # Apply spatial and sequence normalization
        norm_sequence = LandmarkNormalizer.normalize_sequence(
            raw_sequence, target_length=sequence_length
        )

        np.save(out_npy_path, norm_sequence)
        return True, base_name, "Success"
    except Exception as e:
        return False, base_name, str(e)

def run_preprocessing(
    raw_dataset_dir: str = config.RAW_DATASET_DIR,
    output_landmarks_dir: str = config.EXTRACTED_LANDMARKS_DIR,
    sequence_length: int = config.SEQUENCE_LENGTH,
    target_fps: int = config.TARGET_FPS,
    max_workers: int = 4,
    overwrite: bool = False,
):
    """Main preprocessing orchestration pipeline."""
    print("=" * 60)
    print("      SIGN LANGUAGE DATASET PREPROCESSING PIPELINE      ")
    print("=" * 60)
    print(f"Raw Dataset Dir       : {raw_dataset_dir}")
    print(f"Output Landmarks Dir  : {output_landmarks_dir}")
    print(f"Target Sequence Len   : {sequence_length} frames")
    print(f"Target FPS            : {target_fps}")
    print(f"Max Workers           : {max_workers}")
    print("=" * 60)

    # 1. Audit Dataset
    cleaner = DatasetCleaner(raw_dataset_dir)
    stats = cleaner.audit_dataset()

    print(f"\nAudit Summary:")
    print(f"  Total Classes           : {stats['num_classes']}")
    print(f"  Valid Video Files       : {stats['total_valid_samples']}")
    print(f"  Corrupted/Invalid Files : {stats['total_corrupted_samples']}")
    print(f"  Mean Video Frame Count  : {stats['mean_frames']:.1f}")
    print(f"  Median Video Frame Count: {stats['median_frames']:.1f}")
    print(f"  Resolutions Detected    : {stats['resolutions']}\n")

    valid_samples = stats["valid_samples"]
    if not valid_samples:
        print("Error: No valid video samples found to preprocess!")
        sys.exit(1)

    # 2. Extract Landmarks using Multiprocessing / Sequential execution
    print("Extracting MediaPipe Holistic landmarks...")
    tasks = [
        (s, output_landmarks_dir, sequence_length, target_fps, overwrite)
        for s in valid_samples
    ]

    success_count = 0
    fail_count = 0

    start_time = time.time()

    # Process in sequential or process pool
    if max_workers <= 1:
        for t in tqdm(tasks, desc="Processing videos"):
            success, name, err = process_single_video(t)
            if success:
                success_count += 1
            else:
                fail_count += 1
                print(f"[FAIL] {name}: {err}")
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_single_video, t) for t in tasks]
            for f in tqdm(as_completed(futures), total=len(tasks), desc="Extracting Landmarks"):
                success, name, err = f.result()
                if success:
                    success_count += 1
                else:
                    fail_count += 1
                    print(f"[FAIL] {name}: {err}")

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("             PREPROCESSING COMPLETE             ")
    print("=" * 60)
    print(f"Successfully processed : {success_count} samples")
    print(f"Failed / Skipped       : {fail_count} samples")
    print(f"Elapsed Time           : {elapsed:.2f} seconds")
    print(f"Output Directory       : {output_landmarks_dir}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract MediaPipe Landmarks from Video Dataset.")
    parser.add_argument("--dataset_dir", type=str, default=config.RAW_DATASET_DIR, help="Path to raw dataset")
    parser.add_argument("--output_dir", type=str, default=config.EXTRACTED_LANDMARKS_DIR, help="Output directory")
    parser.add_argument("--seq_len", type=int, default=config.SEQUENCE_LENGTH, help="Sequence length")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing extracted landmarks")
    args = parser.parse_args()

    run_preprocessing(
        raw_dataset_dir=args.dataset_dir,
        output_landmarks_dir=args.output_dir,
        sequence_length=args.seq_len,
        max_workers=args.workers,
        overwrite=args.overwrite,
    )
