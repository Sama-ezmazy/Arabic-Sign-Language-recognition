import numpy as np
import os

folder = "extracted_landmarks"

file = None

for root, dirs, files in os.walk(folder):
    for f in files:
        if f.endswith(".npy"):
            file = os.path.join(root, f)
            break
    if file:
        break

if file is None:
    print("❌ مفيش ملفات .npy")
else:
    data = np.load(file)

    print("📁 File:", file)
    print("📐 Shape:", data.shape)
    print("🔢 Total values:", data.size)