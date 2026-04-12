# src/merge_and_process.py - MERGE HAM10000 + ISIC → REBUILD .npy FILES
import numpy as np
import os
import sys
sys.path.append('src')

from isic_loader import load_isic_pixels

print("=" * 60)
print("🔗 MERGING HAM10000 + ISIC DATASETS")
print("=" * 60)

# ── 1. Load existing HAM10000 .npy files ────────────────────────
print("\n📂 Loading existing HAM10000 pixel data...")

required = [
    'data/X_train_pixels.npy',
    'data/X_test_pixels.npy',
    'data/y_train.npy',
    'data/y_test.npy'
]
for f in required:
    if not os.path.exists(f):
        print(f"❌ Missing: {f}")
        print("Run: python src/ham10000_loader.py first")
        exit()

X_train_ham = np.load('data/X_train_pixels.npy')
X_test_ham  = np.load('data/X_test_pixels.npy')
y_train_ham = np.load('data/y_train.npy')
y_test_ham  = np.load('data/y_test.npy')

print(f"  HAM10000 train : {len(X_train_ham)} images")
print(f"  HAM10000 test  : {len(X_test_ham)} images")
print(f"  Benign  (0)    : {int((y_train_ham==0).sum())}")
print(f"  Malignant (1)  : {int((y_train_ham==1).sum())}")

# ── 2. Load ISIC Train + Test ────────────────────────────────────
print("\n📂 Loading ISIC Train images...")
X_isic_train, y_isic_train = load_isic_pixels(split='Train')

print("\n📂 Loading ISIC Test images...")
X_isic_test, y_isic_test = load_isic_pixels(split='Test')

if X_isic_train is None or X_isic_test is None:
    print("❌ ISIC loading failed. Check folder path.")
    exit()

print(f"\n  ISIC train : {len(X_isic_train)} images")
print(f"  ISIC test  : {len(X_isic_test)} images")

# ── 3. Merge ─────────────────────────────────────────────────────
print("\n🔗 Merging...")

X_train_merged = np.concatenate([X_train_ham, X_isic_train], axis=0)
y_train_merged = np.concatenate([y_train_ham, y_isic_train], axis=0)
X_test_merged  = np.concatenate([X_test_ham,  X_isic_test],  axis=0)
y_test_merged  = np.concatenate([y_test_ham,  y_isic_test],  axis=0)

print(f"\n📊 MERGED SUMMARY")
print(f"  Train : {len(X_train_merged)} images  "
      f"| benign={int((y_train_merged==0).sum())}  "
      f"malignant={int((y_train_merged==1).sum())}")
print(f"  Test  : {len(X_test_merged)} images  "
      f"| benign={int((y_test_merged==0).sum())}  "
      f"malignant={int((y_test_merged==1).sum())}")

# ── 4. Backup originals ──────────────────────────────────────────
print("\n💾 Backing up original HAM10000 .npy files...")
for fname in ['X_train_pixels', 'X_test_pixels', 'y_train', 'y_test']:
    src = f'data/{fname}.npy'
    dst = f'data/{fname}_ham_backup.npy'
    if not os.path.exists(dst):
        os.rename(src, dst)
        print(f"  {src} → {dst}")
    else:
        print(f"  ⏭️  Backup already exists: {dst}")

# ── 5. Save merged ───────────────────────────────────────────────
print("\n💾 Saving merged .npy files...")
np.save('data/X_train_pixels.npy', X_train_merged)
np.save('data/X_test_pixels.npy',  X_test_merged)
np.save('data/y_train.npy',        y_train_merged)
np.save('data/y_test.npy',         y_test_merged)

print("  ✅ data/X_train_pixels.npy")
print("  ✅ data/X_test_pixels.npy")
print("  ✅ data/y_train.npy")
print("  ✅ data/y_test.npy")

print("\n" + "=" * 60)
print("✅ MERGE COMPLETE!")
print("=" * 60)
print("\n🎯 NEXT — retrain your models (no changes needed):")
print("   python src/train_pixel_models.py")
print("=" * 60)