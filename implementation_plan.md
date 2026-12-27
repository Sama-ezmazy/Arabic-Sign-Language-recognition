# Hybrid Landmark Pipeline Implementation Plan (Hands + Pose/Head)

Upgrading the feature extraction and normalization pipeline from single-hand detection (`63` features) to a **Hybrid MediaPipe Pipeline** combining dedicated `mp.solutions.hands` (for high-precision hand tracking) and `mp.solutions.pose` (for head, facial anchor points, and upper-body posture).

## User Review Required

> [!IMPORTANT]
> **Data Preprocessing & Retraining Required:** Changing feature extraction dimensions means all raw dataset videos must be re-processed using `python preprocess.py --overwrite`, followed by model re-training via `python train.py`.

> [!NOTE]
> **Why Hybrid instead of Holistic?**
> MediaPipe Holistic crops hand regions based on Pose wrist estimates, causing frequent hand detection drops during fast gestures. 
> The **Hybrid approach** runs `mp.solutions.hands` directly on the full frame (maximizing hand sensitivity) while simultaneously running `mp.solutions.pose` for head/shoulder geometry.

## Proposed Hybrid Feature Schema (Total: 171 Features)

1. **Upper-Body Pose & Head Anchor Points (45 features):**
   - 15 Pose Landmarks (Landmarks `0` to `14`: Nose, Eye inner/outer/center, Ears, Mouth corners, Shoulders, Elbows, Wrists).
   - Each landmark: `(x, y, z)` = $15 \times 3 = 45$ features.
2. **Left Hand Keypoints (63 features):**
   - 21 Hand Landmarks $\times (x, y, z) = 63$ features (padded with zeros if left hand not detected).
3. **Right Hand Keypoints (63 features):**
   - 21 Hand Landmarks $\times (x, y, z) = 63$ features (padded with zeros if right hand not detected).

**Total Feature Vector Length:** $45 + 63 + 63 = 171$ features per frame.

---

## Proposed Changes

### Configuration

#### [MODIFY] [config.py](file:///c:/Users/samae/Downloads/sign%20language%20anti/config.py)
- Update `FEATURE_DIM = 171` (45 Upper Body + 63 Left Hand + 63 Right Hand).
- Update feature dimension constants to reflect upper-body pose + two hands schema.

---

### Utility Modules

#### [MODIFY] [feature_extractor.py](file:///c:/Users/samae/Downloads/sign%20language%20anti/utils/feature_extractor.py)
- Initialize both `self.mp_hands.Hands` and `self.mp_pose.Pose`.
- Implement dual extraction in `extract_landmarks_from_frame`:
  1. Extract Upper-Body Pose (points 0..14) -> 45 features.
  2. Extract Left Hand (points 0..20) -> 63 features.
  3. Extract Right Hand (points 0..20) -> 63 features.
- Concatenate into a unified 171-dimensional vector per frame.

#### [MODIFY] [normalizer.py](file:///c:/Users/samae/Downloads/sign%20language%20anti/utils/normalizer.py)
- Update `HAND_DIM` / `FEATURE_DIM` constant to `171`.
- Update `normalize_frame`:
  - Normalize Pose landmarks relative to Shoulder Center and scale by Shoulder Distance.
  - Normalize Left and Right Hand landmarks relative to Shoulder Center (capturing hand position relative to head/shoulders) as well as hand wrist scaling.

---

### Real-Time Inference & Webcam

#### [MODIFY] [webcam.py](file:///c:/Users/samae/Downloads/sign%20language%20anti/webcam.py)
- Update landmark extractor initialization to use the hybrid Pose + Hands detector.
- Update skeleton drawing functions to render Pose lines (Head, Shoulders, Arms) alongside Hand connections.
- Ensure sliding window deque handles 171-dimensional vectors.

---

### Batch Preprocessing & Training

#### [MODIFY] [preprocess.py](file:///c:/Users/samae/Downloads/sign%20language%20anti/preprocess.py)
- Ensure worker functions initialize the hybrid extractor properly.

#### [MODIFY] [train.py](file:///c:/Users/samae/Downloads/sign%20language%20anti/train.py)
- Update input shape and docstrings for 171 feature dimensions.

---

## Verification Plan

### Automated Tests & Pipeline Run
- Execute pre-flight check script to verify feature extraction shape on sample videos:
  `python -c "from utils.feature_extractor import MediaPipeFeatureExtractor; e=MediaPipeFeatureExtractor(); print(e.extract_landmarks_from_frame(...).shape)"`
- Run preprocessing on dataset: `python preprocess.py --workers 4 --overwrite`
- Run training pipeline: `python train.py --epochs 30`

### Manual Verification
- Test real-time detection via `python webcam.py` to confirm smooth rendering of Pose (Head/Shoulders) and Hand keypoints, and verify prediction stability.
