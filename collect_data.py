"""
collect_data.py — Interactive Sign Language Data Collection Tool
================================================================
Records multiple video samples automatically.

Controls:
  SPACE  → Start automatic batch recording
  S      → Next word
  A      → Previous word
  Q      → Quit / Stop recording
  R      → Redo last recording (delete it)
  N      → Add new class name
  Numbers 0-9 → Jump to class by index
"""

import os

os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import time
import argparse
import numpy as np

from config import config


# ─── Config ────────────────────────────────────────────────────────────────────

RECORD_SECONDS = 3        # Length of each video
TARGET_FPS = 30           # FPS
COUNTDOWN_SECS = 3        # Countdown before each recording
GAP_SECONDS = 1           # Gap between videos
MIN_SAMPLES_GOAL = 30     # Target samples per class

CAMERA_INDEX = config.WEBCAM_INDEX


# ─── Classes ───────────────────────────────────────────────────────────────────

def get_classes() -> list:
    """Load existing class list."""

    landmark_dir = config.EXTRACTED_LANDMARKS_DIR

    if os.path.exists(landmark_dir):
        classes = sorted([
            d for d in os.listdir(landmark_dir)
            if os.path.isdir(os.path.join(landmark_dir, d))
        ])

        if classes:
            return classes

    raw_dir = config.RAW_DATASET_DIR

    if os.path.exists(raw_dir):
        return sorted([
            d for d in os.listdir(raw_dir)
            if os.path.isdir(os.path.join(raw_dir, d))
        ])

    return []


def count_existing_samples(class_name: str) -> int:
    """Count existing videos for a class."""

    class_path = os.path.join(
        config.RAW_DATASET_DIR,
        class_name
    )

    if not os.path.exists(class_path):
        return 0

    return len([
        f for f in os.listdir(class_path)
        if f.lower().endswith(
            (".mp4", ".avi", ".mov", ".mkv")
        )
    ])


def next_sample_path(class_name: str) -> str:
    """Return next available sample filename."""

    class_path = os.path.join(
        config.RAW_DATASET_DIR,
        class_name
    )

    os.makedirs(class_path, exist_ok=True)

    existing = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(
            (".mp4", ".avi", ".mov", ".mkv")
        )
    ]

    idx = len(existing) + 1

    while os.path.exists(
        os.path.join(
            class_path,
            f"sample_{idx:04d}.mp4"
        )
    ):
        idx += 1

    return os.path.join(
        class_path,
        f"sample_{idx:04d}.mp4"
    )


# ─── UI ────────────────────────────────────────────────────────────────────────

def draw_class_list(frame, classes, current_idx, counts, h, w):

    panel_w = 280

    panel = np.zeros(
        (h, panel_w, 3),
        dtype=np.uint8
    )

    panel[:] = (25, 25, 35)

    cv2.putText(
        panel,
        "CLASSES",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 215, 0),
        2
    )

    cv2.putText(
        panel,
        f"Goal: {MIN_SAMPLES_GOAL} per class",
        (10, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (150, 150, 150),
        1
    )

    visible = 20

    start = max(
        0,
        current_idx - visible // 2
    )

    end = min(
        len(classes),
        start + visible
    )

    start = max(
        0,
        end - visible
    )

    for i, idx in enumerate(range(start, end)):

        cls = classes[idx]

        cnt = counts.get(cls, 0)

        progress = min(
            cnt / MIN_SAMPLES_GOAL,
            1.0
        )

        y = 80 + i * 30

        if idx == current_idx:

            cv2.rectangle(
                panel,
                (5, y - 16),
                (panel_w - 5, y + 8),
                (50, 100, 200),
                -1
            )

            color = (255, 255, 255)

        else:

            color = (
                (180, 180, 180)
                if cnt < MIN_SAMPLES_GOAL
                else (80, 220, 80)
            )

        bar_w = int(
            (panel_w - 100) * progress
        )

        bar_color = (
            (80, 220, 80)
            if progress >= 1.0
            else (0, 140, 255)
        )

        cv2.rectangle(
            panel,
            (panel_w - 90, y - 10),
            (
                panel_w - 90 + bar_w,
                y - 2
            ),
            bar_color,
            -1
        )

        label = f"{idx:02d}. {cls[:18]}"

        cv2.putText(
            panel,
            label,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

        cv2.putText(
            panel,
            str(cnt),
            (panel_w - 30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            bar_color,
            1
        )

    return np.hstack([
        frame,
        panel
    ])


# ─── Main Collector ────────────────────────────────────────────────────────────

def run_collector(custom_class: str = None):

    classes = get_classes()

    if not classes:

        print("[ERROR] No classes found.")

        print(
            f"Dataset dir: "
            f"{config.RAW_DATASET_DIR}"
        )

        return

    current_idx = 0

    if custom_class:

        if custom_class in classes:

            current_idx = classes.index(
                custom_class
            )

        else:

            classes.append(custom_class)

            classes = sorted(classes)

            current_idx = classes.index(
                custom_class
            )

            os.makedirs(
                os.path.join(
                    config.RAW_DATASET_DIR,
                    custom_class
                ),
                exist_ok=True
            )

    # ─── Camera ────────────────────────────────────────────────────────────────

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():

        print(
            f"[ERROR] Cannot open webcam "
            f"at index {CAMERA_INDEX}"
        )

        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        960
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        540
    )

    frame_w = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    frame_h = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    # ─── State ─────────────────────────────────────────────────────────────────

    state = "IDLE"

    countdown_start = 0
    record_start = 0
    gap_start = 0

    writer = None

    last_saved_path = None

    # Batch variables

    batch_total = 0
    batch_current = 0

    counts = {
        cls: count_existing_samples(cls)
        for cls in classes
    }

    # ─── Instructions ─────────────────────────────────────────────────────────

    print("\n" + "=" * 60)

    print(
        "       SIGN LANGUAGE DATA COLLECTION TOOL"
    )

    print("=" * 60)

    print(
        f"Classes found: {len(classes)}"
    )

    print(
        f"Recording: {RECORD_SECONDS}s"
    )

    print(
        f"Gap: {GAP_SECONDS}s"
    )

    print("-" * 60)

    print(
        "SPACE → Start batch recording"
    )

    print(
        "S     → Next class"
    )

    print(
        "A     → Previous class"
    )

    print(
        "R     → Delete last recording"
    )

    print(
        "N     → Add new class"
    )

    print(
        "Q     → Quit / Stop"
    )

    print("=" * 60)

    # ─── Main Loop ─────────────────────────────────────────────────────────────

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        raw_frame = frame.copy()
        frame = cv2.flip(frame, 1)

        current_class = classes[current_idx]

        sample_count = counts.get(
            current_class,
            0
        )

        # ═══════════════════════════════════════════════════════════════════════
        # COUNTDOWN
        # ═══════════════════════════════════════════════════════════════════════

        if state == "COUNTDOWN":

            elapsed = (
                time.time()
                - countdown_start
            )

            remaining = (
                COUNTDOWN_SECS
                - int(elapsed)
            )

            if remaining <= 0:

                state = "RECORDING"

                record_start = time.time()

                save_path = next_sample_path(
                    current_class
                )

                last_saved_path = save_path

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                writer = cv2.VideoWriter(
                    save_path,
                    fourcc,
                    TARGET_FPS,
                    (frame_w, frame_h)
                )

                print(
                    f"  ● REC "
                    f"[{batch_current}/{batch_total}] "
                    f"{current_class} → "
                    f"{os.path.basename(save_path)}"
                )

            else:

                overlay = frame.copy()

                cv2.rectangle(
                    overlay,
                    (0, 0),
                    (frame_w, frame_h),
                    (0, 0, 0),
                    -1
                )

                cv2.addWeighted(
                    overlay,
                    0.45,
                    frame,
                    0.55,
                    0,
                    frame
                )

                cv2.putText(
                    frame,
                    str(remaining),
                    (
                        frame_w // 2 - 40,
                        frame_h // 2 + 30
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    5,
                    (255, 255, 255),
                    8,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    f"GET READY: "
                    f"{current_class.upper()}",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 215, 255),
                    2,
                    cv2.LINE_AA
                )

        # ═══════════════════════════════════════════════════════════════════════
        # RECORDING
        # ═══════════════════════════════════════════════════════════════════════

        elif state == "RECORDING":

            elapsed = (
                time.time()
                - record_start
            )

            remaining = max(
                0,
                RECORD_SECONDS - elapsed
            )

            writer.write(raw_frame)

            # REC indicator

            cv2.circle(
                frame,
                (30, 30),
                12,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                f"REC  {remaining:.1f}s",
                (50, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            # Batch counter

            cv2.putText(
                frame,
                f"{current_class}  "
                f"{batch_current}/{batch_total}",
                (15, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # Progress bar

            progress = (
                elapsed
                / RECORD_SECONDS
            )

            bar_x2 = int(
                frame_w * progress
            )

            cv2.rectangle(
                frame,
                (0, frame_h - 8),
                (bar_x2, frame_h),
                (0, 0, 255),
                -1
            )

            # Finished recording

            if elapsed >= RECORD_SECONDS:

                writer.release()

                writer = None

                counts[current_class] = (
                    count_existing_samples(
                        current_class
                    )
                )

                print(
                    f"  ✓ Saved "
                    f"{os.path.basename(last_saved_path)}"
                )

                # Check if batch finished

                if batch_current >= batch_total:

                    state = "IDLE"

                    print(
                        f"\n✓ Batch finished! "
                        f"{batch_total} videos saved "
                        f"for '{current_class}'.\n"
                    )

                else:

                    # Move to gap before next video

                    gap_start = time.time()

                    state = "GAP"

        # ═══════════════════════════════════════════════════════════════════════
        # GAP
        # ═══════════════════════════════════════════════════════════════════════

        elif state == "GAP":

            elapsed = (
                time.time()
                - gap_start
            )

            remaining = max(
                0,
                GAP_SECONDS - elapsed
            )

            cv2.rectangle(
                frame,
                (0, 0),
                (frame_w, 100),
                (20, 20, 30),
                -1
            )

            cv2.putText(
                frame,
                "GET READY...",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 215, 255),
                2
            )

            cv2.putText(
                frame,
                f"Next: "
                f"{batch_current + 1}/"
                f"{batch_total}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"{remaining:.1f}s",
                (
                    frame_w // 2 - 40,
                    frame_h // 2
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (255, 255, 255),
                3
            )

            if elapsed >= GAP_SECONDS:

                batch_current += 1

                countdown_start = time.time()

                state = "COUNTDOWN"

        # ═══════════════════════════════════════════════════════════════════════
        # IDLE
        # ═══════════════════════════════════════════════════════════════════════

        if state == "IDLE":

            cv2.rectangle(
                frame,
                (0, 0),
                (frame_w, 100),
                (20, 20, 30),
                -1
            )

            cv2.putText(
                frame,
                f"CLASS: "
                f"{current_class.upper()}",
                (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            progress = min(
                sample_count
                / MIN_SAMPLES_GOAL,
                1.0
            )

            pct_color = (
                (80, 220, 80)
                if progress >= 1.0
                else (0, 160, 255)
            )

            cv2.putText(
                frame,
                f"Samples: "
                f"{sample_count}/"
                f"{MIN_SAMPLES_GOAL}",
                (15, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                pct_color,
                2,
                cv2.LINE_AA
            )

            bar_w = int(
                (frame_w - 30)
                * progress
            )

            cv2.rectangle(
                frame,
                (15, 88),
                (15 + bar_w, 98),
                pct_color,
                -1
            )

            cv2.rectangle(
                frame,
                (15, 88),
                (frame_w - 15, 98),
                (80, 80, 80),
                1
            )

            cv2.rectangle(
                frame,
                (0, frame_h - 50),
                (frame_w, frame_h),
                (20, 20, 30),
                -1
            )

            cv2.putText(
                frame,
                "SPACE=Start Batch  "
                "S=Next  A=Prev  "
                "R=Redo  Q=Quit",
                (10, frame_h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA
            )

        # ═══════════════════════════════════════════════════════════════════════
        # CLASS LIST
        # ═══════════════════════════════════════════════════════════════════════

        display = draw_class_list(
            frame,
            classes,
            current_idx,
            counts,
            frame_h,
            frame_w
        )

        cv2.imshow(
            "Sign Language Data Collector",
            display
        )

        # ═══════════════════════════════════════════════════════════════════════
        # KEY HANDLING
        # ═══════════════════════════════════════════════════════════════════════

        key = cv2.waitKey(1) & 0xFF

        # Q → Quit

        if key == ord("q"):

            print("\n[INFO] Stopping...")

            break

        # SPACE → Start batch

        elif (
            key == ord(" ")
            and state == "IDLE"
        ):

            # Ask for number of videos

            cap.release()

            cv2.destroyAllWindows()

            try:

                batch_total = int(
                    input(
                        "\nHow many videos do you want "
                        "to record? "
                    )
                )

                if batch_total <= 0:

                    print(
                        "[ERROR] Number must be > 0"
                    )

                    cap = cv2.VideoCapture(
                        CAMERA_INDEX
                    )

                    cap.set(
                        cv2.CAP_PROP_FRAME_WIDTH,
                        960
                    )

                    cap.set(
                        cv2.CAP_PROP_FRAME_HEIGHT,
                        540
                    )

                    continue

            except ValueError:

                print(
                    "[ERROR] Enter a valid number."
                )

                cap = cv2.VideoCapture(
                    CAMERA_INDEX
                )

                cap.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    960
                )

                cap.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    540
                )

                continue

            # Reopen camera

            cap = cv2.VideoCapture(
                CAMERA_INDEX
            )

            cap.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                960
            )

            cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                540
            )

            batch_current = 1

            countdown_start = time.time()

            state = "COUNTDOWN"

            print(
                f"\nStarting batch:"
                f" {batch_total} videos"
            )

            print(
                f"Class: {current_class}"
            )

        # S → Next class

        elif (
            key == ord("s")
            and state == "IDLE"
        ):

            current_idx = (
                current_idx + 1
            ) % len(classes)

        # A → Previous class

        elif (
            key == ord("a")
            and state == "IDLE"
        ):

            current_idx = (
                current_idx - 1
            ) % len(classes)

        # R → Delete last recording

        elif (
            key == ord("r")
            and state == "IDLE"
            and last_saved_path
        ):

            if os.path.exists(
                last_saved_path
            ):

                os.remove(
                    last_saved_path
                )

                counts[current_class] = (
                    count_existing_samples(
                        current_class
                    )
                )

                print(
                    f"✗ Deleted: "
                    f"{os.path.basename(last_saved_path)}"
                )

                last_saved_path = None

        # N → Add new class

        elif (
            key == ord("n")
            and state == "IDLE"
        ):

            cap.release()

            cv2.destroyAllWindows()

            new_name = input(
                "Enter new class name: "
            ).strip()

            if new_name:

                classes.append(new_name)

                classes = sorted(classes)

                current_idx = classes.index(
                    new_name
                )

                counts[new_name] = 0

                os.makedirs(
                    os.path.join(
                        config.RAW_DATASET_DIR,
                        new_name
                    ),
                    exist_ok=True
                )

                print(
                    f"+ Added class: "
                    f"'{new_name}'"
                )

            cap = cv2.VideoCapture(
                CAMERA_INDEX
            )

            cap.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                960
            )

            cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                540
            )

        # Number keys 0-9

        elif (
            ord("0") <= key <= ord("9")
            and state == "IDLE"
        ):

            num = key - ord("0")

            if num < len(classes):

                current_idx = num

    # ─── Cleanup ───────────────────────────────────────────────────────────────

    if writer:

        writer.release()

    cap.release()

    cv2.destroyAllWindows()

    print(
        "\n[INFO] Data collection finished."
    )

    print(
        "[INFO] Next steps:"
    )

    print(
        "  1. python preprocess.py"
    )

    print(
        "  2. python train.py"
    )


# ─── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=
        "Sign Language Data Collection Tool"
    )

    parser.add_argument(
        "--class_name",
        type=str,
        default=None,
        help=
        "Start with a specific class name"
    )

    args = parser.parse_args()

    run_collector(
        custom_class=args.class_name
    )