# src/train_pixel_models.py - TRAINS ON ACTUAL IMAGE PIXELS
import numpy as np
import joblib
import os
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("=" * 60)
print("🎯 PIXEL-BASED MODEL TRAINING")
print("=" * 60)

# Check for pixel data
if not os.path.exists('data/X_train_pixels.npy'):
    print("❌ Pixel data not found!")
    print("Run: python src/ham10000_loader.py first")
    exit()

print("📂 Loading pixel data...")
X_train = np.load('data/X_train_pixels.npy')
X_test = np.load('data/X_test_pixels.npy')
y_train = np.load('data/y_train.npy')
y_test = np.load('data/y_test.npy')

print(f"✅ Training on {len(X_train)} images")
print(f"✅ Testing on {len(X_test)} images")
print(f"📐 Each image: {X_train.shape[1]} pixel features")

# Use smaller sample for faster training (optional)
if len(X_train) > 2000:
    print("\n⚡ Using 2000 samples for faster training...")
    X_train = X_train[:2000]
    y_train = y_train[:2000]
    X_test = X_test[:500]
    y_test = y_test[:500]

# Train models
models = {}
results = {}

print("\n" + "=" * 60)
print("🤖 TRAINING ON IMAGE PIXELS...")
print("=" * 60)

# 1. K-Nearest Neighbors
print("\n1. 🎯 Training KNN on pixels...")
start = time.time()
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)
models['knn'] = knn
results['knn'] = knn_acc
print(f"   ✅ Accuracy: {knn_acc:.3f}")

# 2. Support Vector Machine
print("\n2. 🎯 Training SVM on pixels...")
start = time.time()
svm = SVC(probability=True, random_state=42)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
models['svm'] = svm
results['svm'] = svm_acc
print(f"   ✅ Accuracy: {svm_acc:.3f}")

# 3. Random Forest (usually best for images)
print("\n3. 🎯 Training Random Forest on pixels...")
start = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
models['rf'] = rf
results['rf'] = rf_acc
print(f"   ✅ Accuracy: {rf_acc:.3f}")

# Save models
os.makedirs('models', exist_ok=True)
for name, model in models.items():
    joblib.dump(model, f'models/{name}_pixel.pkl')

print("\n" + "=" * 60)
print("📊 PIXEL MODEL PERFORMANCE")
print("=" * 60)

for name, acc in results.items():
    print(f"{name.upper():15} {acc:.3f} ({acc*100:.1f}%)")

# Best model
best_name = max(results, key=results.get)
print(f"\n🏆 BEST PIXEL MODEL: {best_name.upper()} ({results[best_name]:.3f})")

print("\n💾 Models saved as:")
for name in models.keys():
    print(f"  - models/{name}_pixel.pkl")

print("\n" + "=" * 60)
print("✅ PIXEL TRAINING COMPLETE!")
print("Launch app: python -m streamlit run app.py")
print("=" * 60)