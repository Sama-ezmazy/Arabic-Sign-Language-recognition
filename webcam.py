import os
import time
import collections
import numpy as np
import cv2
import tensorflow as tf
import mediapipe as mp
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

from config import config
from utils.data_loader import DataLoader
from utils.normalizer import LandmarkNormalizer


# ─── Arabic text rendering helpers ────────────────────────────────────────
# cv2.putText only supports Latin/ASCII glyphs (Hershey fonts), so any
# Arabic text comes out as "?????". These helpers render Arabic correctly
# by shaping + reordering the text and drawing it with PIL, then compositing
# the result back onto the OpenCV (numpy) frame.

def prepare_text(text):
    text = str(text)
    return get_display(arabic_reshaper.reshape(text))


@lru_cache(maxsize=32)
def get_font(size):
    for path in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def pil_overlay(frame, draw_fn):
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw_fn(draw)
    frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_arabic_text(frame, text, xy, size=30, fill=(255, 255, 255)):
    """Draws Arabic (or mixed) text onto an OpenCV frame at position xy=(x, y)."""
    def _draw(draw):
        font = get_font(size)
        display = prepare_text(text)
        draw.text(xy, display, font=font, fill=fill)
    pil_overlay(frame, _draw)


# ─── Tuning knobs ─────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD    = 0.70    # Min confidence to show a prediction
VOTE_WINDOW             = 5       # Consecutive frames the same word must win
SEQUENCE_LENGTH         = config.SEQUENCE_LENGTH   # 30 frames
# NOTE: was 10. Predicting that early meant normalize_sequence had to stretch
# a partial (often mid-transition) window up to SEQUENCE_LENGTH, which is the
# main source of the "جرثومة أثناء الانتقال بين حروف" misfires.
MIN_FRAMES              = max(20, SEQUENCE_LENGTH - 8)
SMOOTHING_WINDOW        = 8       # Frames to average probabilities over
LANDMARK_SMOOTH_WINDOW  = 3       # Moving-average window applied to raw keypoints
MOTION_THRESHOLD        = 0.015   # Mean per-landmark frame-to-frame movement considered "still"
HISTORY_MAXLEN          = 6       # Words shown in the history strip
FEATURE_DIM             = config.FEATURE_DIM  # 63


def clean_label(raw_label: str) -> str:
    """Strips the class number prefix from labels like '0032_ا' → 'ا'."""
    if '_' in raw_label:
        return raw_label.split('_', 1)[1]
    return raw_label


class RealTimeSignRecognizer:
    """Continuous sliding-window sign language recognition."""

    def __init__(
        self,
        model_path: str = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME),
        encoder_path: str = os.path.join(config.MODELS_DIR, config.ENCODER_FILENAME),
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. Run: python train.py")
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(
                f"Encoder not found at '{encoder_path}'. Run: python train.py")

        print("[INFO] Loading model and encoder...")
        self.model = tf.keras.models.load_model(model_path)
        self.label_encoder = DataLoader.load_label_encoder(encoder_path)
        self.classes = self.label_encoder.classes_
        print(f"[INFO] Ready — {len(self.classes)} classes loaded.\n")

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing  = mp.solutions.drawing_utils

        # Rolling buffers
        self.frame_buffer      = collections.deque(maxlen=SEQUENCE_LENGTH)
        self.prob_history      = collections.deque(maxlen=SMOOTHING_WINDOW)
        self.vote_buffer       = collections.deque(maxlen=VOTE_WINDOW)
        self.recent_words      = collections.deque(maxlen=HISTORY_MAXLEN)
        self.conf_history      = collections.deque(maxlen=60)  # for sparkline

        # Landmark-stability state
        self.raw_kp_buffer     = collections.deque(maxlen=LANDMARK_SMOOTH_WINDOW)
        self.prev_smoothed_kp  = None
        self.hand_label_lock   = None  # "Right"/"Left" — locked for the current buffer window

        # Display state
        self.display_word      = ""
        self.display_conf      = 0.0
        self.last_locked_word  = ""

    # ── Landmark extraction ───────────────────────────────────────────────────
    def _results_to_keypoints(self, results) -> np.ndarray:
        """Convert MediaPipe results → 63-d landmark vector (with left-hand mirroring).

        Once a hand label ("Right"/"Left") has been picked for the current
        buffer window, we keep using that same label for as long as it's
        visible. MediaPipe's own Left/Right classification can flicker
        frame-to-frame; without this lock, half a sequence could be built
        from the right hand and the other half from a mirrored left hand,
        which looks like a completely different trajectory to the model.
        """
        hand_vec = np.zeros(21 * 3, dtype=np.float32)

        if results.multi_hand_landmarks and results.multi_handedness:
            target_hand = None
            is_left = False

            # Prefer the hand matching the current lock, if we have one.
            if self.hand_label_lock is not None:
                for i, handedness in enumerate(results.multi_handedness):
                    label = handedness.classification[0].label
                    if label == self.hand_label_lock:
                        target_hand = results.multi_hand_landmarks[i]
                        is_left = (label == "Left")
                        break

            # No lock yet, or the locked hand isn't visible this frame —
            # fall back to the original Right-preferred selection.
            if target_hand is None:
                for i, handedness in enumerate(results.multi_handedness):
                    label = handedness.classification[0].label
                    if label == "Right":
                        target_hand = results.multi_hand_landmarks[i]
                        is_left = False
                        break
                    elif label == "Left" and target_hand is None:
                        target_hand = results.multi_hand_landmarks[i]
                        is_left = True

                if target_hand is not None and self.hand_label_lock is None:
                    self.hand_label_lock = "Left" if is_left else "Right"

            if target_hand:
                pts = []
                for lm in target_hand.landmark:
                    x = lm.x
                    if is_left:
                        x = 1.0 - x  # Mirror Left Hand
                    pts.append([x, lm.y, lm.z])
                hand_vec = np.array(pts, dtype=np.float32).flatten()

        return hand_vec

    def _smooth_keypoints(self, kp: np.ndarray) -> np.ndarray:
        """Light moving-average smoothing to damp MediaPipe tracking jitter."""
        self.raw_kp_buffer.append(kp)
        return np.mean(self.raw_kp_buffer, axis=0).astype(np.float32)

    def _reset_sequence_state(self):
        """Clear everything tied to the current sliding-window sequence."""
        self.frame_buffer.clear()
        self.prob_history.clear()
        self.vote_buffer.clear()
        self.raw_kp_buffer.clear()
        self.prev_smoothed_kp = None
        self.hand_label_lock = None
        self.display_word = ""
        self.display_conf = 0.0
        self.last_locked_word = ""

    # ── Skeleton drawing ─────────────────────────────────────────────────────
    def _draw_landmarks(self, frame, results):
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label
                color1 = (245, 117, 66) if label == "Right" else (200, 40, 120)
                color2 = (200, 40, 120) if label == "Right" else (245, 117, 66)

                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color1, 2, 3),
                    self.mp_drawing.DrawingSpec(color2, 2, 2))

    # ── Confidence sparkline ─────────────────────────────────────────────────
    def _draw_sparkline(self, frame, x, y, w, h):
        if len(self.conf_history) < 2:
            return
        pts = list(self.conf_history)
        for i in range(1, len(pts)):
            x1 = x + int((i - 1) / len(pts) * w)
            x2 = x + int(i / len(pts) * w)
            y1 = y + h - int(pts[i - 1] * h)
            y2 = y + h - int(pts[i] * h)
            color = (50, 205, 50) if pts[i] >= CONFIDENCE_THRESHOLD else (60, 60, 200)
            cv2.line(frame, (x1, y1), (x2, y2), color, 2)

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self, camera_index: int = config.WEBCAM_INDEX):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open webcam at index {camera_index}.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        prev_time = time.time()

        print("=" * 55)
        print("  SIGN LANGUAGE RECOGNITION  —  SLIDING WINDOW MODE")
        print("=" * 55)
        print("  q → Quit       r → Reset       s → Screenshot")
        print("=" * 55 + "\n")

        with self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:

            no_hand_counter = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                h, w = frame.shape[:2]

                # ── 1. MediaPipe inference (ONE call per frame) ───────────────
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_rgb.flags.writeable = False
                results = holistic.process(img_rgb)
                img_rgb.flags.writeable = True

                self._draw_landmarks(frame, results)

                # Flip frame AFTER drawing so UI acts as a mirror, but model gets unflipped data
                frame = cv2.flip(frame, 1)

                # ── 2. Hand Gating & Buffer Management ────────────────────────
                has_hands = bool(results.multi_hand_landmarks)
                motion = 0.0

                if has_hands:
                    no_hand_counter = 0
                    raw_kp = self._results_to_keypoints(results)
                    kp = self._smooth_keypoints(raw_kp)

                    if self.prev_smoothed_kp is not None:
                        motion = float(np.mean(np.abs(kp - self.prev_smoothed_kp)))
                    self.prev_smoothed_kp = kp

                    self.frame_buffer.append(kp)
                else:
                    no_hand_counter += 1
                    # If hands are hidden for > 10 frames (~0.3s), clear buffers
                    if no_hand_counter > 10:
                        self._reset_sequence_state()

                # ── 3. Predict as soon as buffer has enough frames ─────────────
                predicted_word = None
                confidence     = 0.0

                buf_len = len(self.frame_buffer)
                if buf_len >= MIN_FRAMES:
                    frames = list(self.frame_buffer)
                    seq   = np.array(frames, dtype=np.float32)
                    norm  = LandmarkNormalizer.normalize_sequence(seq, SEQUENCE_LENGTH)
                    inp   = np.expand_dims(norm, axis=0)

                    probs = self.model.predict(inp, verbose=0)[0]
                    self.prob_history.append(probs)

                    # Smooth over recent frames
                    avg_probs  = np.mean(self.prob_history, axis=0)
                    best_idx   = int(np.argmax(avg_probs))
                    confidence = float(avg_probs[best_idx])

                    self.conf_history.append(confidence)

                    if confidence >= CONFIDENCE_THRESHOLD:
                        predicted_word = clean_label(self.classes[best_idx])

                # ── 4. Majority-vote debounce to prevent flickering ───────────
                # A frame only gets to vote if the hand is actually holding
                # still (motion <= MOTION_THRESHOLD). Frames captured mid
                # transition between two signs are excluded instead of being
                # allowed to drag the vote toward an unrelated class.
                is_stable = (not has_hands) or (motion <= MOTION_THRESHOLD)
                vote_candidate = predicted_word if is_stable else None

                if has_hands:
                    self.vote_buffer.append(vote_candidate)
                    if len(self.vote_buffer) == VOTE_WINDOW:
                        non_null = [w for w in self.vote_buffer if w is not None]
                        if len(non_null) >= VOTE_WINDOW * 0.6:
                            # Most common word must win ≥60% of votes
                            word_counts = collections.Counter(non_null)
                            top_word, top_cnt = word_counts.most_common(1)[0]
                            if top_cnt >= VOTE_WINDOW * 0.6:
                                if top_word != self.last_locked_word:
                                    self.display_word     = top_word
                                    self.display_conf     = confidence
                                    self.last_locked_word = top_word
                                    if (not self.recent_words or
                                            self.recent_words[-1] != top_word):
                                        self.recent_words.append(top_word)
                        elif len(non_null) < VOTE_WINDOW * 0.2:
                            # If confidence is very low consistently, clear display
                            self.display_word = ""
                            self.display_conf = 0.0

                # ── 5. FPS ────────────────────────────────────────────────────
                now      = time.time()
                fps      = 1.0 / (now - prev_time + 1e-6)
                prev_time = now

                # ── 6. UI overlay ─────────────────────────────────────────────
                # Top banner
                cv2.rectangle(frame, (0, 0), (w, 100), (15, 15, 20), -1)

                if self.display_word:
                    sign_text  = self.display_word
                    sign_color = (255, 255, 255)
                else:
                    sign_text  = "Performing..."
                    sign_color = (140, 140, 140)

                draw_arabic_text(frame, f"SIGN: {sign_text}", (20, 30),
                                  size=34, fill=sign_color)

                # Confidence badge
                conf_pct   = self.display_conf * 100
                badge_color = (50, 205, 50) if self.display_conf >= 0.80 else \
                              (0, 200, 255) if self.display_conf >= 0.60 else (60, 60, 200)
                cv2.putText(frame, f"{conf_pct:.0f}%", (20, 88),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, badge_color, 2, cv2.LINE_AA)

                # Confidence bar
                bar_x1, bar_x2_max = 100, w - 20
                bar_filled = int((bar_x2_max - bar_x1) * min(self.display_conf, 1.0))
                cv2.rectangle(frame, (bar_x1, 68), (bar_x2_max, 84), (50, 50, 50), -1)
                if bar_filled > 0:
                    cv2.rectangle(frame, (bar_x1, 68),
                                  (bar_x1 + bar_filled, 84), badge_color, -1)
                cv2.rectangle(frame, (bar_x1, 68), (bar_x2_max, 84), (100, 100, 100), 1)

                # Threshold marker line on bar
                thresh_x = bar_x1 + int((bar_x2_max - bar_x1) * CONFIDENCE_THRESHOLD)
                cv2.line(frame, (thresh_x, 64), (thresh_x, 88), (255, 255, 0), 2)

                # FPS + buffer fill (top right)
                hand_detected = bool(results.multi_hand_landmarks)
                status_dot_color = (0, 220, 0) if hand_detected else (0, 0, 180)
                cv2.circle(frame, (w - 20, 20), 8, status_dot_color, -1)
                cv2.putText(frame, f"FPS {fps:.0f}  BUF {len(self.frame_buffer)}/{SEQUENCE_LENGTH}",
                            (w - 220, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (160, 160, 160), 1, cv2.LINE_AA)

                # Confidence sparkline (bottom right)
                spark_x, spark_y, spark_w, spark_h = w - 200, h - 80, 180, 60
                cv2.rectangle(frame, (spark_x - 5, spark_y - 5),
                              (spark_x + spark_w + 5, spark_y + spark_h + 5),
                              (30, 30, 30), -1)
                cv2.putText(frame, "CONF", (spark_x, spark_y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)
                self._draw_sparkline(frame, spark_x, spark_y, spark_w, spark_h)

                # History strip (bottom)
                cv2.rectangle(frame, (0, h - 52), (w - 215, h), (15, 15, 20), -1)
                history_str = "  →  ".join(self.recent_words) if self.recent_words else "---"
                draw_arabic_text(frame, f"History: {history_str}", (15, h - 40),
                                  size=26, fill=(255, 215, 0))

                cv2.imshow("Sign Language Recognition  |  q=Quit  r=Reset", frame)

                # ── Key handling ──────────────────────────────────────────────
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    self.conf_history.clear()
                    self._reset_sequence_state()
                    print("[INFO] Reset.")
                elif key == ord("s"):
                    path = f"screenshot_{int(time.time())}.png"
                    cv2.imwrite(path, frame)
                    print(f"[INFO] Screenshot saved: {path}")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = RealTimeSignRecognizer()
    app.run()