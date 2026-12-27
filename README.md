# Arabic Sign Language Recognition (Sign → Text)

> 🚧 **Work in progress.** I'm still improving the model, so the results and code here will change.

Real-time recognition of **Arabic Sign Language** from a webcam or a video file, translated into Arabic text.
Built with **MediaPipe Hands** for landmark extraction and a **TensorFlow/Keras** sequence model (Conv1D + BiLSTM + Multi-Head Self-Attention).

- **303 sign classes**: words, phrases and Arabic letters (e.g. السلام عليكم، أهلاً وسهلاً، اسمي، أم، أخت …)
- **99.2% test accuracy** on a random split (macro F1 ≈ 0.993), see [Results](#results) for what that does and doesn't measure
- Real-time webcam app with Arabic text overlay

---

## 🎥 Demo



https://github.com/user-attachments/assets/a795cd13-e3e7-4b41-9a93-7d6237d76714




If the player above doesn't show, watch the demo here: [assets/demo.mp4](assets/demo.mp4)

---

## 📦 Dataset

The videos are about **40 GB**, so they are **not** in this repo. Download the public datasets from their official pages below.

The signs come from three sources:

| Source | What it's used for | License |
|---|---|---|
| [KArSL](https://hamzah-luqman.github.io/KArSL/) (Sidig et al., 2021) | Most of the signs: letters, numbers, health, family, verbs and more | Not stated on its page, citation requested |
| [Egyptian Sign Language](https://data.mendeley.com/datasets/39tbt2jd7r/2) (Ahmed Métwalli, 2025) | Egyptian everyday signs. The current model uses "عامل ايه" from it | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **My own recordings** | "انا", "اسمي", "عمري" and "و رحمة الله و بركاته", recorded with `collect_data.py` | Not published |

<details>
<summary>Citations</summary>

- A. A. I. Sidig, H. Luqman, S. Mahmoud, M. Mohandes. *KArSL: Arabic Sign Language Database.* ACM TALLIP, 20(1), 1–19, 2021.
- A. Métwalli. *Egyptian Sign Language.* Mendeley Data, V2, 2025. doi: [10.17632/39tbt2jd7r.2](https://doi.org/10.17632/39tbt2jd7r.2)

</details>

After downloading, arrange the videos in the project folder as `dataset/` (one subfolder per sign, holding `.mp4` clips):

```
dataset/
├── السلام عليكم/
│   ├── clip_001.mp4
│   └── ...
├── أهلا وسهلاً/
└── ...
```

> You only need the dataset to **re-train** the model. The trained model is already in `models/`, so the webcam demo works without it.

---

## 🚀 Quick Start

### 1. Install

Use **Python 3.11** (TensorFlow 2.15). The saved models need this TensorFlow version.

```bash
pip install -r requirements.txt
```

### 2. Run the real-time webcam demo

```bash
python webcam.py
```

On Windows you can also double-click `RUN_WEBCAM.bat`.

**Controls:** `q` quit · `r` reset the prediction buffer · `s` save a screenshot

### 3. Predict a video file

```bash
python predict.py --video "path/to/video.mp4" --top_k 3
```

---

## 🧠 Training from scratch

```bash
# 1. Extract MediaPipe landmarks from the raw videos -> extracted_landmarks/
python preprocess.py --dataset_dir dataset --seq_len 30 --workers 4

# 2. Train
python train.py --epochs 80 --batch_size 32 --lr 0.001

# 3. Fine-tune it (gives a few extra epochs to the "السلام عليكم" sign)
python finetune.py

# 4. Evaluate on the test split (confusion matrix + report in models/metrics/)
python evaluate.py
```

`train.py` writes `models/best_model.keras`, and `finetune.py` turns it into `models/best_model_finetuned.keras`, which is the model the webcam app, `predict.py` and `evaluate.py` load. To evaluate the model before fine-tuning, run `python evaluate.py --model models/best_model.keras`.

---

## 🔬 Model Architecture

```
Input landmarks (batch, 30 frames, 63 features)
        │
Masking (ignores zero-padded frames)
        │
Conv1D temporal convolution + Dropout
        │
BiLSTM(128) → BiLSTM(64)
        │
Multi-Head Self-Attention
        │
Global Average + Max Pooling
        │
Dense(128) → Dropout(0.4) → Softmax (303 classes)
```

Each frame is one hand: 21 landmarks × (x, y, z) = 63 features. The right hand is used when both are visible, and a left hand is mirrored. Landmarks are centred on the wrist and scaled by the hand size, so predictions depend less on where you stand or how far you are from the camera.

### Results

| Metric | Score |
|---|---|
| Test accuracy | 99.2% |
| Macro precision | 0.994 |
| Macro recall | 0.993 |
| Macro F1 | 0.993 |

These numbers are for the model from `train.py`, before fine-tuning, on 2,264 test clips.

### Limitations

- The train/test split is **random by clip**, so the same people appear in both. Accuracy on a new person is expected to be lower and hasn't been measured yet.
- Only **one hand** is tracked, without body pose or facial expression, so signs that depend on them are harder to tell apart.
- It recognizes isolated signs, not full sentences.

![Training curves](models/metrics/training_curves.png)

---

## 📁 Project Structure

```
├── assets/demo.mp4             # Demo video
├── models/
│   ├── best_model_finetuned.keras   # Model used by the webcam app
│   ├── best_model.tflite            # For mobile (before fine-tuning)
│   ├── label_encoder.pkl
│   ├── training_history.json
│   └── metrics/                     # Training curves, confusion matrix, report
├── utils/
│   ├── dataset_cleaner.py      # Finds corrupted / unreadable videos
│   ├── feature_extractor.py    # MediaPipe Hands landmark extraction
│   ├── normalizer.py           # Spatial normalization & resampling
│   ├── data_loader.py          # Data pipeline & augmentation
│   ├── metrics_visualizer.py   # Plots
│   └── exporter.py             # TFLite / ONNX export
├── config.py                   # All settings in one place
├── collect_data.py             # Record your own sign clips
├── preprocess.py               # Landmark extraction
├── train.py / finetune.py      # Training
├── evaluate.py / diagnose_model.py
├── predict.py                  # Predict a video file
├── webcam.py                   # Real-time app
└── requirements.txt
```

---

## 📄 License

The code is released under the [MIT License](LICENSE). The datasets are not covered by it and keep their own terms.
