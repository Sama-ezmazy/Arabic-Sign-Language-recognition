"""
diagnose_model.py — Test model on actual KArSL videos vs live webcam frames
============================================================================
This reveals the domain gap between training data and live webcam input.
"""
import os, sys, glob, random
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import cv2
import tensorflow as tf

sys.stdout.reconfigure(encoding='utf-8')

from config import config
from utils.data_loader import DataLoader
from utils.feature_extractor import MediaPipeFeatureExtractor
from utils.normalizer import LandmarkNormalizer

def test_on_videos():
    """Test model predictions on actual KArSL test videos."""
    model_path = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME)
    encoder_path = os.path.join(config.MODELS_DIR, config.ENCODER_FILENAME)

    print("[INFO] Loading model...")
    model = tf.keras.models.load_model(model_path)
    label_encoder = DataLoader.load_label_encoder(encoder_path)
    classes = label_encoder.classes_

    # Grab some test videos from KArSL
    test_dir = os.path.join(config.BASE_DIR, "kArSL", "test", "0001-0070")
    if not os.path.exists(test_dir):
        print(f"[ERROR] Test dir not found: {test_dir}")
        return

    # Load KArSL label mapping
    import pandas as pd
    excel_path = os.path.join(config.BASE_DIR, "kArSL", "KARSL-502_Labels.xlsx")
    df = pd.read_excel(excel_path)
    id_to_label = {}
    for _, row in df.iterrows():
        sid = f"{int(row['SignID']):04d}"
        arb = str(row['Sign-Arabic']).strip()
        id_to_label[sid] = f"{sid}_{arb}"

    extractor = MediaPipeFeatureExtractor(static_image_mode=False)

    # Test on 20 random videos
    class_dirs = sorted(os.listdir(test_dir))
    random.seed(42)

    correct = 0
    total = 0
    results = []

    for class_id in class_dirs[:20]:  # First 20 classes
        class_path = os.path.join(test_dir, class_id)
        if not os.path.isdir(class_path):
            continue

        videos = [f for f in os.listdir(class_path) if f.endswith('.mp4')]
        if not videos:
            continue

        video = random.choice(videos)
        video_path = os.path.join(class_path, video)
        true_label = id_to_label.get(class_id, class_id)

        # Extract landmarks
        raw_seq = extractor.extract_landmarks_from_video(video_path)
        norm_seq = LandmarkNormalizer.normalize_sequence(raw_seq, target_length=config.SEQUENCE_LENGTH)
        inp = np.expand_dims(norm_seq, axis=0)

        # Predict
        probs = model.predict(inp, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        pred_label = classes[pred_idx]

        is_correct = pred_label == true_label
        if is_correct:
            correct += 1
        total += 1

        status = "OK" if is_correct else "WRONG"
        results.append((true_label, pred_label, confidence, status))
        print(f"  [{status}] True: {true_label:25s} | Pred: {pred_label:25s} | Conf: {confidence:.3f}")

    extractor.close()
    print(f"\n{'='*60}")
    print(f"  Video Test Accuracy: {correct}/{total} = {correct/total*100:.1f}%")
    print(f"{'='*60}")


def compare_landmarks():
    """Compare landmark distributions between KArSL videos and live webcam."""
    extractor = MediaPipeFeatureExtractor(static_image_mode=False)

    # 1. Grab landmarks from a KArSL video
    test_dir = os.path.join(config.BASE_DIR, "kArSL", "test", "0001-0070")
    class_dirs = sorted(os.listdir(test_dir))
    video_path = None
    for cd in class_dirs:
        cp = os.path.join(test_dir, cd)
        vids = [f for f in os.listdir(cp) if f.endswith('.mp4')]
        if vids:
            video_path = os.path.join(cp, vids[0])
            break

    if video_path:
        vid_seq = extractor.extract_landmarks_from_video(video_path)
        vid_norm = LandmarkNormalizer.normalize_sequence(vid_seq, config.SEQUENCE_LENGTH)

        # Statistics
        vid_nonzero = np.count_nonzero(vid_norm) / vid_norm.size * 100

        print(f"\n{'='*60}")
        print(f"  KARSL VIDEO LANDMARKS ANALYSIS")
        print(f"{'='*60}")
        print(f"  Video: {os.path.basename(video_path)}")
        print(f"  Raw frames: {vid_seq.shape[0]}")
        print(f"  Normalized shape: {vid_norm.shape}")
        print(f"  Overall non-zero: {vid_nonzero:.1f}%")
        print(f"  Hand mean: {np.mean(np.abs(vid_norm)):.4f}")

    # 2. Grab 30 frames from webcam
    print(f"\n{'='*60}")
    print(f"  WEBCAM LANDMARKS ANALYSIS (30 frames)")
    print(f"{'='*60}")
    print(f"  Capturing 30 frames from webcam...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Can't open webcam")
        return

    frames_kp = []
    for _ in range(60):  # capture 60 frames, use last 30
        ret, frame = cap.read()
        if not ret:
            break
        # flip frame like webcam.py does before showing (extractor handles BGR2RGB)
        frame = cv2.flip(frame, 1)
        kp = extractor.extract_landmarks_from_frame(frame)
        frames_kp.append(kp)

    cap.release()

    if len(frames_kp) >= 30:
        cam_seq = np.array(frames_kp[-30:], dtype=np.float32)
        cam_norm = LandmarkNormalizer.normalize_sequence(cam_seq, config.SEQUENCE_LENGTH)

        cam_nonzero = np.count_nonzero(cam_norm) / cam_norm.size * 100

        print(f"  Webcam frames captured: {len(frames_kp)}")
        print(f"  Overall non-zero: {cam_nonzero:.1f}%")
        print(f"  Hand mean: {np.mean(np.abs(cam_norm)):.4f}")

        # Compare
        if video_path:
            print(f"\n{'='*60}")
            print(f"  DISTRIBUTION COMPARISON")
            print(f"{'='*60}")
            diff = abs(np.mean(np.abs(vid_norm)) - np.mean(np.abs(cam_norm)))
            print(f"  Hand distribution gap: {diff:.4f}")

            if diff > 0.1:
                print(f"\n  ⚠️  SIGNIFICANT HAND LANDMARK GAP DETECTED!")
                print(f"  The webcam hand landmarks differ significantly from training data.")
            if cam_nonzero < 10:
                print(f"\n  ⚠️  HANDS NOT DETECTED! MediaPipe can't see your hands.")
                print(f"  Make sure your hands are visible and well-lit.")

    extractor.close()


if __name__ == "__main__":
    print("=" * 60)
    print("  MODEL DIAGNOSIS — Video Test + Webcam Comparison")
    print("=" * 60)

    print("\n[PHASE 1] Testing model on actual KArSL test videos...\n")
    test_on_videos()

    print("\n[PHASE 2] Comparing landmark distributions...\n")
    compare_landmarks()
