# src/train_final.py - COMPLETE TRAINING SCRIPT
import pandas as pd
import numpy as np
import joblib
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("🎯 SKIN CANCER MODEL TRAINING - FINAL VERSION")
print("=" * 60)

# 1. LOAD HAM10000 DATASET
print("\n📂 Step 1: Loading HAM10000 dataset...")

# Check which files are available
data_files = os.listdir('data')
print(f"Found {len(data_files)} files in data/ folder:")

# Look for pixel data files
pixel_file = None
for file in data_files:
    if 'hmnist_28_28' in file:
        pixel_file = f'data/{file}'
        print(f"✅ Found pixel data: {file}")
        break

if pixel_file is None:
    print("❌ ERROR: No HAM10000 pixel data found!")
    print("Make sure you extracted skin-cancer-mnist-ham10000.zip to data/ folder")
    exit()

# Load the data
print(f"\n📊 Loading {pixel_file}...")
df = pd.read_csv(pixel_file)
print(f"✅ Loaded {len(df)} images, {len(df.columns)} columns")

# Last column is label (0-6), rest are pixels
X = df.iloc[:, :-1].values  # Pixel values (28x28x3 = 2352 features)
y = df.iloc[:, -1].values   # Labels 0-6

# Convert to binary classification
# Medical mapping: 0-3 are benign, 4-6 are malignant
# 0: bkl, 1: nv, 2: df, 3: vasc, 4: mel, 5: bcc, 6: akiec
y_binary = (y >= 4).astype(int)

print(f"\n📊 Dataset Statistics:")
print(f"Total images: {len(X)}")
print(f"Features per image: {X.shape[1]} (28x28x3 pixels)")
print(f"Benign images: {np.sum(y_binary==0)} ({np.sum(y_binary==0)/len(y_binary)*100:.1f}%)")
print(f"Malignant images: {np.sum(y_binary==1)} ({np.sum(y_binary==1)/len(y_binary)*100:.1f}%)")

# 2. PREPROCESS DATA
print("\n🔧 Step 2: Preprocessing data...")

# Normalize pixel values (0-255 → 0-1)
X = X / 255.0

# Split into train/test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, 
    test_size=0.2, 
    stratify=y_binary,
    random_state=42
)

print(f"Training set: {X_train.shape} ({len(y_train)} images)")
print(f"Test set: {X_test.shape} ({len(y_test)} images)")

# Optional: Use smaller subset for faster training
print("\n⚡ Using 2000 samples for faster training (optional)...")
if len(X_train) > 2000:
    X_train = X_train[:2000]
    y_train = y_train[:2000]
    X_test = X_test[:500]
    y_test = y_test[:500]

# 3. TRAIN MODELS
print("\n" + "=" * 60)
print("🤖 Step 3: Training Machine Learning Models")
print("=" * 60)

models = {}
results = {}

# A. K-Nearest Neighbors
print("\n1. 🎯 Training K-Nearest Neighbors (KNN)...")
start_time = time.time()
knn = KNeighborsClassifier(
    n_neighbors=5,
    weights='distance',
    algorithm='auto'
)
knn.fit(X_train, y_train)
knn_time = time.time() - start_time

# Predictions
y_pred_knn = knn.predict(X_test)
knn_accuracy = accuracy_score(y_test, y_pred_knn)
knn_proba = knn.predict_proba(X_test)

models['knn'] = knn
results['knn'] = {
    'accuracy': knn_accuracy,
    'time': knn_time,
    'predictions': y_pred_knn
}
print(f"   ✅ Accuracy: {knn_accuracy:.3f} | Time: {knn_time:.1f}s")

# B. Support Vector Machine
print("\n2. 🎯 Training Support Vector Machine (SVM)...")
start_time = time.time()
svm = SVC(
    C=1.0,
    kernel='rbf',
    probability=True,
    random_state=42
)
svm.fit(X_train, y_train)
svm_time = time.time() - start_time

# Predictions
y_pred_svm = svm.predict(X_test)
svm_accuracy = accuracy_score(y_test, y_pred_svm)
svm_proba = svm.predict_proba(X_test)

models['svm'] = svm
results['svm'] = {
    'accuracy': svm_accuracy,
    'time': svm_time,
    'predictions': y_pred_svm
}
print(f"   ✅ Accuracy: {svm_accuracy:.3f} | Time: {svm_time:.1f}s")

# C. Random Forest
print("\n3. 🎯 Training Random Forest...")
start_time = time.time()
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)
rf.fit(X_train, y_train)
rf_time = time.time() - start_time

# Predictions
y_pred_rf = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_proba = rf.predict_proba(X_test)

models['rf'] = rf
results['rf'] = {
    'accuracy': rf_accuracy,
    'time': rf_time,
    'predictions': y_pred_rf
}
print(f"   ✅ Accuracy: {rf_accuracy:.3f} | Time: {rf_time:.1f}s")

# 4. EVALUATE MODELS
print("\n" + "=" * 60)
print("📊 Step 4: Model Evaluation")
print("=" * 60)

# Compare model performance
print("\n📈 MODEL PERFORMANCE COMPARISON:")
print("-" * 40)
for name, result in results.items():
    print(f"{name.upper():15} Accuracy: {result['accuracy']:.3f} ({result['accuracy']*100:.1f}%)")

# Find best model
best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
best_accuracy = results[best_model_name]['accuracy']
print(f"\n🏆 BEST MODEL: {best_model_name.upper()} ({best_accuracy:.3f} accuracy)")

# Detailed classification report for best model
print(f"\n📋 Classification Report for {best_model_name.upper()}:")
best_model = models[best_model_name]
y_pred_best = results[best_model_name]['predictions']
print(classification_report(y_test, y_pred_best, 
                           target_names=['Benign', 'Malignant']))

# Confusion matrix visualization
print("\n🎯 Confusion Matrix (Best Model):")
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title(f'Confusion Matrix - {best_model_name.upper()}')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png')
print("✅ Saved confusion matrix to models/confusion_matrix.png")

# 5. SAVE MODELS
print("\n" + "=" * 60)
print("💾 Step 5: Saving Trained Models")
print("=" * 60)

# Create models directory
os.makedirs('models', exist_ok=True)

# Save each model
for name, model in models.items():
    filename = f'models/{name}_final.pkl'
    joblib.dump(model, filename)
    print(f"✅ Saved {name} to {filename}")

# Save the scaler (if used) and test data for later evaluation
joblib.dump((X_test, y_test), 'models/test_data.pkl')
print("✅ Saved test data to models/test_data.pkl")

# 6. CREATE MODEL INFO FILE
print("\n" + "=" * 60)
print("📄 Step 6: Creating Model Documentation")
print("=" * 60)

model_info = {
    'training_date': time.strftime("%Y-%m-%d %H:%M:%S"),
    'dataset': 'HAM10000 (hmnist_28_28)',
    'total_samples': len(X),
    'train_samples': len(X_train),
    'test_samples': len(X_test),
    'input_shape': f"28x28x3 ({X.shape[1]} features)",
    'class_distribution': {
        'benign': int(np.sum(y_binary==0)),
        'malignant': int(np.sum(y_binary==1))
    },
    'model_performance': {
        name: {
            'accuracy': float(results[name]['accuracy']),
            'training_time': float(results[name]['time'])
        }
        for name in results.keys()
    },
    'best_model': best_model_name,
    'best_accuracy': float(best_accuracy)
}

# Save model info
import json
with open('models/model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)

print("✅ Saved model information to models/model_info.json")

print("\n" + "=" * 60)
print("🎉 TRAINING COMPLETE! NEXT STEPS:")
print("=" * 60)
print("\n1. ✅ Models saved to /models/ folder:")
print("   • knn_final.pkl")
print("   • svm_final.pkl")
print("   • rf_final.pkl")
print("\n2. 🚀 Update your app.py to use these models:")
print("   Change: joblib.load('models/knn.pkl')")
print("   To:     joblib.load('models/knn_final.pkl')")
print("\n3. 🌐 Run your app:")
print("   python -m streamlit run app.py")
print("\n4. 📊 Check confusion matrix:")
print("   models/confusion_matrix.png")
print("\n" + "=" * 60)