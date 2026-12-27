# pyrefly: ignore [missing-import]
import numpy as np
import tensorflow as tf
import os
from config import config
from utils.data_loader import DataLoader
from utils.feature_extractor import MediaPipeFeatureExtractor
from utils.normalizer import LandmarkNormalizer
import pandas as pd

model_path = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME)
model = tf.keras.models.load_model(model_path)
encoder_path = os.path.join(config.MODELS_DIR, config.ENCODER_FILENAME)
label_encoder = DataLoader.load_label_encoder(encoder_path)
classes = label_encoder.classes_

test_dir = os.path.join(config.BASE_DIR, 'kArSL', 'test', '0001-0070')
excel_path = os.path.join(config.BASE_DIR, 'kArSL', 'KARSL-502_Labels.xlsx')
df = pd.read_excel(excel_path)
id_to_label = {f"{int(row['SignID']):04d}": f"{int(row['SignID']):04d}_{str(row['Sign-Arabic']).strip()}" for _, row in df.iterrows()}

extractor = MediaPipeFeatureExtractor(static_image_mode=False)
correct = 0
total = 0

for class_id in sorted(os.listdir(test_dir))[:20]:
    class_path = os.path.join(test_dir, class_id)
    videos = [f for f in os.listdir(class_path) if f.endswith('.mp4')]
    if not videos: continue
    video_path = os.path.join(class_path, videos[0])
    true_label = id_to_label.get(class_id, class_id)
    
    raw_seq = extractor.extract_landmarks_from_video(video_path)
    
    # Zero out lower body (landmarks 23-32)
    for frame in raw_seq:
        pose = frame[:132].reshape(33, 4)
        pose[23:33, :] = 0.0
        frame[:132] = pose.flatten()
        
    norm_seq = LandmarkNormalizer.normalize_sequence(raw_seq, target_length=config.SEQUENCE_LENGTH)
    inp = np.expand_dims(norm_seq, axis=0)
    
    probs = model.predict(inp, verbose=0)[0]
    pred_label = classes[np.argmax(probs)]
    if pred_label == true_label: correct += 1
    total += 1

print(f'Accuracy with lower body zeroed: {correct}/{total} = {correct/total*100:.1f}%')
