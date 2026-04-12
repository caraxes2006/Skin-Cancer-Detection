# src/isic_loader.py - LOADS ISIC 9-CLASS FOLDER STRUCTURE
import os
import cv2
import numpy as np

# Exact folder name from your data/ directory
ISIC_DIR = 'data/Skin cancer ISIC The International Skin Imaging Collaboration'

# Exact lowercase folder names → binary label (0=benign, 1=malignant)
LABEL_MAP = {
    'actinic keratosis':        1,  # malignant (pre-cancerous)
    'basal cell carcinoma':     1,  # malignant
    'melanoma':                 1,  # malignant
    'squamous cell carcinoma':  1,  # malignant
    'dermatofibroma':           0,  # benign
    'nevus':                    0,  # benign
    'pigmented benign keratosis': 0, # benign
    'seborrheic keratosis':     0,  # benign
    'vascular lesion':          0,  # benign
}

def load_isic_pixels(split='Train', target_size=(28, 28)):
    """
    Load ISIC images from folder structure, resize to 28x28,
    normalize and return X (pixels) and y (binary labels)
    matching HAM10000 format exactly.
    """
    split_dir = os.path.join(ISIC_DIR, split)

    if not os.path.exists(split_dir):
        print(f"❌ ISIC {split} folder not found at: {split_dir}")
        return None, None

    X, y = [], []
    skipped = 0

    for class_folder in sorted(os.listdir(split_dir)):
        folder_path = os.path.join(split_dir, class_folder)
        if not os.path.isdir(folder_path):
            continue

        label = LABEL_MAP.get(class_folder.lower())
        if label is None:
            print(f"  ⏭️  Skipping unknown folder: {class_folder}")
            continue

        images_in_class = 0
        for img_file in os.listdir(folder_path):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img_path = os.path.join(folder_path, img_file)
            img = cv2.imread(img_path)

            if img is None:
                skipped += 1
                continue

            # BGR → RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Resize to 28x28
            img = cv2.resize(img, target_size)
            # Normalize 0-255 → 0-1
            img = img / 255.0
            # Flatten to 2352 features (matches HAM10000)
            X.append(img.flatten())
            y.append(label)
            images_in_class += 1

        print(f"  ✅ {class_folder}: {images_in_class} images (label={label})")

    if skipped > 0:
        print(f"  ⚠️  Skipped {skipped} unreadable images")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)