import os
os.environ['GLOG_minloglevel'] = '2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import mediapipe as mp
from typing import Tuple, Optional, List

class MediaPipeFeatureExtractor:
    """Wrapper class for MediaPipe Hands landmark extraction."""

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=2,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def extract_landmarks_from_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Extracts landmark vector (63 features) from a single BGR image frame.

        Vector composition:
        - Hand landmarks: 21 keypoints x (x, y, z) = 63 features
        If multiple hands, picks one (right over left).
        If left hand is picked, it mirrors it (1-x) to act as a right hand.

        Args:
            frame_bgr: Input OpenCV BGR image frame.

        Returns:
            np.ndarray of shape (63,)
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False

        results = self.hands.process(frame_rgb)
        
        hand_vec = np.zeros(21 * 3, dtype=np.float32)

        if results.multi_hand_landmarks and results.multi_handedness:
            # We want to pick the dominant hand. If there's a Right hand, take it.
            # Otherwise, take Left hand and mirror it.
            target_hand = None
            is_left = False
            
            for i, handedness in enumerate(results.multi_handedness):
                label = handedness.classification[0].label # "Left" or "Right"
                if label == "Right":
                    target_hand = results.multi_hand_landmarks[i]
                    is_left = False
                    break # Found a right hand, use it
                elif label == "Left" and target_hand is None:
                    target_hand = results.multi_hand_landmarks[i]
                    is_left = True
                    
            if target_hand:
                pts = []
                for lm in target_hand.landmark:
                    x = lm.x
                    if is_left:
                        x = 1.0 - x # Mirror Left Hand to act like Right Hand
                    pts.append([x, lm.y, lm.z])
                hand_vec = np.array(pts, dtype=np.float32).flatten()

        return hand_vec

    def extract_landmarks_from_video(
        self, video_path: str, target_fps: Optional[int] = None
    ) -> np.ndarray:
        """Extracts sequence of landmark vectors from a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {video_path}")

        sequence = []
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = 1

        if target_fps and original_fps and original_fps > target_fps:
            frame_interval = int(round(original_fps / target_fps))

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                keypoints = self.extract_landmarks_from_frame(frame)
                sequence.append(keypoints)

            frame_idx += 1

        cap.release()

        if len(sequence) == 0:
            return np.zeros((1, 63), dtype=np.float32)

        return np.array(sequence, dtype=np.float32)

    def close(self):
        """Release MediaPipe resources."""
        self.hands.close()
