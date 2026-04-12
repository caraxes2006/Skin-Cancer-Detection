# src/ham10000_loader.py - LOADS BOTH METADATA AND PIXEL DATA
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

print("=" * 60)
print("📂 HAM10000 DATA LOADER - COMPLETE")
print("=" * 60)

# 1. First check what files we have
print("🔍 Checking available data files...")

data_files = os.listdir('data')
print(f"Found {len(data_files)} files in data/ folder:")

for file in sorted(data_files):
    if file.endswith('.csv'):
        size = os.path.getsize(f'data/{file}') / (1024*1024)
        print(f"  📄 {file} ({size:.1f} MB)")

# 2. Load PIXEL DATA (28x28 images) - BEST FOR ML
print("\n" + "=" * 60)
print("📷 LOADING PIXEL DATA (28x28 images)")
print("=" * 60)

pixel_file = None
for file in ['hmnist_28_28_RGB.csv', 'hmnist_28_28_L.csv']:
    if os.path.exists(f'data/{file}'):
        pixel_file = f'data/{file}'
        break

if pixel_file:
    print(f"📁 Loading: {pixel_file}")
    pixel_df = pd.read_csv(pixel_file)

    # Last column is label (0-6), rest are pixels
    X_pixels = pixel_df.iloc[:, :-1].values
    y        = pixel_df.iloc[:, -1].values

    # ── CORRECT binary mapping for hmnist label encoding ──────
    # 0 = akiec  → MALIGNANT
    # 1 = bcc    → MALIGNANT
    # 2 = bkl    → benign
    # 3 = df     → benign
    # 4 = mel    → MALIGNANT
    # 5 = nv     → benign
    # 6 = vasc   → benign
    MALIGNANT_LABELS = {0, 1, 4}
    y_binary = np.array([1 if label in MALIGNANT_LABELS else 0 for label in y])

    print(f"✅ Loaded {len(X_pixels)} images")
    print(f"📊 Shape: {X_pixels.shape[1]} features per image")
    print(f"\n📋 Class distribution (before balancing):")
    print(f"   Benign    (0): {int((y_binary == 0).sum())}")
    print(f"   Malignant (1): {int((y_binary == 1).sum())}")

    # Split first, then normalize
    X_train_pixels, X_test_pixels, y_train, y_test = train_test_split(
        X_pixels, y_binary, test_size=0.2, stratify=y_binary, random_state=42
    )

    # Normalize pixels (0-255 → 0-1)
    X_train_pixels = X_train_pixels / 255.0
    X_test_pixels  = X_test_pixels  / 255.0

    # Save for pixel model training
    np.save('data/X_train_pixels.npy', X_train_pixels)
    np.save('data/X_test_pixels.npy',  X_test_pixels)
    np.save('data/y_train.npy',        y_train)
    np.save('data/y_test.npy',         y_test)

    print(f"\n💾 Saved pixel data:")
    print("  - data/X_train_pixels.npy")
    print("  - data/X_test_pixels.npy")
    print("  - data/y_train.npy")
    print("  - data/y_test.npy")

else:
    print("❌ No pixel data found, using metadata only")

# 3. Also load METADATA
print("\n" + "=" * 60)
print("📋 LOADING PATIENT METADATA")
print("=" * 60)

if os.path.exists('data/HAM10000_metadata.csv'):
    metadata = pd.read_csv('data/HAM10000_metadata.csv')

    malignant_types = ['mel', 'bcc', 'akiec']
    metadata['target'] = metadata['dx'].apply(lambda x: 1 if x in malignant_types else 0)
    metadata['age'].fillna(metadata['age'].median(), inplace=True)

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    metadata['location_encoded'] = le.fit_transform(metadata['localization'])

    metadata.to_csv('data/processed_metadata.csv', index=False)
    print(f"✅ Saved metadata: data/processed_metadata.csv")
else:
    print("⚠️ Metadata not found")

print("\n" + "=" * 60)
print("✅ DATA LOADING COMPLETE!")
print("=" * 60)

if pixel_file:
    print("\n🎯 NEXT STEPS:")
    print("1. Merge with ISIC dataset:")
    print("   python src/merge_and_process.py")
    print("\n2. Train PIXEL models:")
    print("   python src/train_pixel_models.py")
