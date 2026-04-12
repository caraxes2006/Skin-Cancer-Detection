# src/train_pixel_models.py - TRAINS ON ACTUAL IMAGE PIXELS (BALANCED)
import numpy as np
import joblib
import os
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils import resample

print("=" * 60)
print("🎯 PIXEL-BASED MODEL TRAINING (BALANCED)")
print("=" * 60)

# Check for pixel data
if not os.path.exists('data/X_train_pixels.npy'):
    print("❌ Pixel data not found!")
    print("Run: python src/ham10000_loader.py first")
    exit()

print("📂 Loading pixel data...")
X_train = np.load('data/X_train_pixels.npy')
X_test  = np.load('data/X_test_pixels.npy')
y_train = np.load('data/y_train.npy')
y_test  = np.load('data/y_test.npy')

print(f"✅ Loaded {len(X_train)} training images")
print(f"✅ Loaded {len(X_test)} test images")
print(f"📐 Each image: {X_train.shape[1]} pixel features")
print(f"\n📊 Class distribution (raw train):")
print(f"   Benign    (0): {int((y_train == 0).sum())}")
print(f"   Malignant (1): {int((y_train == 1).sum())}")
print(f"\n📊 Class distribution (raw test):")
print(f"   Benign    (0): {int((y_test == 0).sum())}")
print(f"   Malignant (1): {int((y_test == 1).sum())}")

# ── Balance Training Set ──────────────────────────────────────────
print("\n⚖️  Balancing training set...")

X_benign    = X_train[y_train == 0]
y_benign    = y_train[y_train == 0]
X_malignant = X_train[y_train == 1]
y_malignant = y_train[y_train == 1]

n_train = min(len(X_benign), len(X_malignant))

X_benign_bal, y_benign_bal = resample(
    X_benign, y_benign,
    n_samples=n_train,
    random_state=42
)
X_malignant_bal, y_malignant_bal = resample(
    X_malignant, y_malignant,
    n_samples=n_train,
    random_state=42
)

X_train_bal = np.concatenate([X_benign_bal, X_malignant_bal])
y_train_bal = np.concatenate([y_benign_bal, y_malignant_bal])

# Shuffle training set
idx = np.random.permutation(len(X_train_bal))
X_train_bal = X_train_bal[idx]
y_train_bal = y_train_bal[idx]

print(f"✅ Balanced training set:")
print(f"   Benign    (0): {int((y_train_bal == 0).sum())}")
print(f"   Malignant (1): {int((y_train_bal == 1).sum())}")
print(f"   Total        : {len(X_train_bal)}")

# ── Balance Test Set ──────────────────────────────────────────────
# Fix: balance the test set too so accuracy metrics are not
# skewed by the original class distribution
print("\n⚖️  Balancing test set...")

X_ben_t = X_test[y_test == 0]
y_ben_t = y_test[y_test == 0]
X_mal_t = X_test[y_test == 1]
y_mal_t = y_test[y_test == 1]

n_test = min(len(X_ben_t), len(X_mal_t))

X_ben_t, y_ben_t = resample(X_ben_t, y_ben_t, n_samples=n_test, random_state=42)
X_mal_t, y_mal_t = resample(X_mal_t, y_mal_t, n_samples=n_test, random_state=42)

X_test_bal = np.concatenate([X_ben_t, X_mal_t])
y_test_bal = np.concatenate([y_ben_t, y_mal_t])

# Shuffle test set
idx_t = np.random.permutation(len(X_test_bal))
X_test_bal = X_test_bal[idx_t]
y_test_bal = y_test_bal[idx_t]

print(f"✅ Balanced test set:")
print(f"   Benign    (0): {int((y_test_bal == 0).sum())}")
print(f"   Malignant (1): {int((y_test_bal == 1).sum())}")
print(f"   Total        : {len(X_test_bal)}")

# ── Cap for training speed ────────────────────────────────────────
MAX_TRAIN = 6000   # increased from 3000 — use all balanced data available
MAX_TEST  = 1500   # increased from 1000

if len(X_train_bal) > MAX_TRAIN:
    print(f"\n⚡ Capping training to {MAX_TRAIN} balanced samples...")
    X_train_bal = X_train_bal[:MAX_TRAIN]
    y_train_bal = y_train_bal[:MAX_TRAIN]

if len(X_test_bal) > MAX_TEST:
    print(f"⚡ Capping test to {MAX_TEST} balanced samples...")
    X_test_bal = X_test_bal[:MAX_TEST]
    y_test_bal = y_test_bal[:MAX_TEST]

print(f"\n📐 Final training size : {len(X_train_bal)}")
print(f"📐 Final test size     : {len(X_test_bal)}")

# ── Train Models ──────────────────────────────────────────────────
models  = {}
results = {}
preds   = {}

print("\n" + "=" * 60)
print("🤖 TRAINING ON BALANCED PIXEL DATA...")
print("=" * 60)

# 1. K-Nearest Neighbors
print("\n1. 🎯 Training KNN...")
start = time.time()
knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn.fit(X_train_bal, y_train_bal)
knn_pred = knn.predict(X_test_bal)
knn_acc  = accuracy_score(y_test_bal, knn_pred)
models['knn']  = knn
results['knn'] = knn_acc
preds['knn']   = knn_pred
print(f"   ✅ Accuracy: {knn_acc:.3f} ({knn_acc*100:.1f}%)  [{time.time()-start:.1f}s]")

# 2. Support Vector Machine
print("\n2. 🎯 Training SVM...")
start = time.time()
svm = SVC(probability=True, kernel='rbf', C=1.0, random_state=42)
svm.fit(X_train_bal, y_train_bal)
svm_pred = svm.predict(X_test_bal)
svm_acc  = accuracy_score(y_test_bal, svm_pred)
models['svm']  = svm
results['svm'] = svm_acc
preds['svm']   = svm_pred
print(f"   ✅ Accuracy: {svm_acc:.3f} ({svm_acc*100:.1f}%)  [{time.time()-start:.1f}s]")

# 3. Random Forest
print("\n3. 🎯 Training Random Forest...")
start = time.time()
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_bal, y_train_bal)
rf_pred = rf.predict(X_test_bal)
rf_acc  = accuracy_score(y_test_bal, rf_pred)
models['rf']  = rf
results['rf'] = rf_acc
preds['rf']   = rf_pred
print(f"   ✅ Accuracy: {rf_acc:.3f} ({rf_acc*100:.1f}%)  [{time.time()-start:.1f}s]")

# ── Save Models ───────────────────────────────────────────────────
os.makedirs('models', exist_ok=True)
for name, model in models.items():
    joblib.dump(model, f'models/{name}_pixel.pkl')

# ── Results ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("📊 MODEL PERFORMANCE SUMMARY (on balanced test set)")
print("=" * 60)
for name, acc in results.items():
    print(f"  {name.upper():20} {acc:.3f}  ({acc*100:.1f}%)")

best_name = max(results, key=results.get)
print(f"\n🏆 BEST MODEL: {best_name.upper()} ({results[best_name]*100:.1f}%)")

# Detailed report for all models
for name in ['knn', 'svm', 'rf']:
    print(f"\n📋 Classification Report — {name.upper()}:")
    print(classification_report(y_test_bal, preds[name],
                                target_names=['Benign', 'Malignant']))

print("\n💾 Models saved:")
for name in models:
    print(f"  - models/{name}_pixel.pkl")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("Launch app: python -m streamlit run app.py")
print("=" * 60)
