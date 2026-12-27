import numpy as np

class LandmarkNormalizer:
    """Class to normalize MediaPipe Hands landmarks for scale and position invariance."""

    HAND_DIM = 63   # 21 * 3

    @classmethod
    def normalize_frame(cls, landmark_vec: np.ndarray) -> np.ndarray:
        """Normalizes a single 63-element hand landmark vector.
        
        Centers at wrist (landmark 0), scales by distance from wrist to middle finger base (landmark 9).
        If the hand is not detected (all zeros), returns zeros.
        """
        norm_vec = landmark_vec.copy()

        if len(norm_vec) != cls.HAND_DIM:
            # Fallback if dimension is wrong
            return norm_vec

        h_raw = norm_vec.reshape(21, 3)

        if np.any(h_raw != 0):
            wrist = h_raw[0].copy()
            middle_finger_base = h_raw[9].copy()
            
            # Scale based on distance from wrist to middle finger base
            hand_scale = np.linalg.norm(wrist - middle_finger_base)
            
            # Fallback scale if distance is too small
            if hand_scale < 1e-5:
                hand_scale = np.max(np.linalg.norm(h_raw - wrist, axis=1))
                if hand_scale < 1e-5:
                    hand_scale = 1.0
                    
            h_raw = (h_raw - wrist) / hand_scale

        return h_raw.flatten()

    @classmethod
    def resample_sequence(cls, sequence: np.ndarray, target_length: int = 30) -> np.ndarray:
        """Resamples sequence of shape (num_frames, 63) to (target_length, 63) using uniform index sampling."""
        num_frames = len(sequence)

        if num_frames == 0:
            return np.zeros((target_length, cls.HAND_DIM), dtype=np.float32)
        elif num_frames == target_length:
            return sequence
        else:
            indices = np.linspace(0, num_frames - 1, target_length, dtype=int)
            return sequence[indices]

    @classmethod
    def normalize_sequence(cls, sequence: np.ndarray, target_length: int = 30) -> np.ndarray:
        """Applies both frame-level spatial normalization and sequence-level resampling."""
        if len(sequence) == 0:
            return np.zeros((target_length, cls.HAND_DIM), dtype=np.float32)
            
        feat_dim = sequence.shape[1]
        if feat_dim != cls.HAND_DIM:
             return cls.resample_sequence(sequence, target_length)

        norm_seq = []
        for frame in sequence:
            norm_seq.append(cls.normalize_frame(frame))
            
        norm_seq = np.array(norm_seq, dtype=np.float32)
        return cls.resample_sequence(norm_seq, target_length)
