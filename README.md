# Arabic Sign Language Recognition (Sign → Text)

Real-time recognition of **Arabic Sign Language** from a webcam or a video file, translated into Arabic text.
Built with **MediaPipe Holistic** for landmark extraction and a **TensorFlow/Keras** sequence model (Conv1D + BiLSTM + Multi-Head Self-Attention).

- **303 sign classes**: words, phrases and Arabic letters (e.g. السلام عليكم، أهلاً وسهلاً، اسمي، أم، أخت …)
- **~99.2% accuracy** on the held-out test split (macro F1 ≈ 0.993)
- Real-time webcam app with Arabic text overlay and optional Arabic text-to-speech

---

## 🎥 Demo



https://github.com/user-attachments/assets/a795cd13-e3e7-4b41-9a93-7d6237d76714




If the player above doesn't show, watch the demo here: [assets/demo.mp4](assets/demo.mp4)

---

## 📦 Dataset

The dataset is about **40 GB**, so it is **not** in this repo. Download it from Google Drive:

👉 **[Dataset on Google Drive](https://drive.google.com/drive/folders/1R8ZI6a1xgRNqUThDFA-X4RT7FJh9WeRr)**

After downloading, put it in the project folder as `dataset/` (one subfolder per sign, holding `.mp4` clips):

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

Python 3.10 is recommended (TensorFlow 2.10).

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

# 3. (optional) Fine-tune the best checkpoint
python finetune.py

# 4. Evaluate on the test split (confusion matrix + report in models/metrics/)
python evaluate.py
```

---

## 🔬 Model Architecture

```
Input landmarks (batch, 30 frames, features)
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

Landmarks are normalized relative to the wrist and shoulders, so predictions don't depend on where you stand or how far you are from the camera.

### Results

| Metric | Score |
|---|---|
| Test accuracy | 99.2% |
| Macro precision | 0.994 |
| Macro recall | 0.993 |
| Macro F1 | 0.993 |

![Training curves](models/metrics/training_curves.png)

---

## 📁 Project Structure

```
├── assets/demo.mp4             # Demo video
├── models/
│   ├── best_model_finetuned.keras   # Model used by the webcam app
│   ├── best_model.keras
│   ├── best_model.tflite            # For mobile
│   ├── label_encoder.pkl
│   ├── training_history.json
│   └── metrics/                     # Training curves, confusion matrix, report
├── utils/
│   ├── dataset_cleaner.py      # Finds corrupted / unreadable videos
│   ├── feature_extractor.py    # MediaPipe Holistic landmark extraction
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
