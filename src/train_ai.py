# Skin Cancer AI Training
print("=== SKIN CANCER AI TRAINING ===")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

print("Step 1: Creating dataset...")
np.random.seed(42)

# Create synthetic skin lesion data
data = pd.DataFrame({
    'asymmetry': np.random.uniform(0, 1, 300),
    'border': np.random.uniform(0, 1, 300),
    'color': np.random.uniform(0, 1, 300),
    'diameter': np.random.uniform(2, 12, 300)
})

# Create labels: 0=benign, 1=malignant
data['is_cancer'] = (
    (data['asymmetry'] > 0.7).astype(int) * 0.3 +
    (data['border'] > 0.6).astype(int) * 0.3 +
    (data['color'] > 0.5).astype(int) * 0.2 +
    (data['diameter'] > 6).astype(int) * 0.2
)
data['is_cancer'] = (data['is_cancer'] > 0.5).astype(int)

print(f"Created {len(data)} skin lesions")
print(f"Benign: {sum(data['is_cancer']==0)}")
print(f"Malignant: {sum(data['is_cancer']==1)}")

print("\nStep 2: Training models...")
X = data[['asymmetry', 'border', 'color', 'diameter']]
y = data['is_cancer']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train three models
models = {
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

for name, model in models.items():
    print(f"  Training {name}...")
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    print(f"    Accuracy: {accuracy*100:.1f}%")

print("\nStep 3: Saving models...")
os.makedirs('../models', exist_ok=True)

for name, model in models.items():
    filename = f"../models/{name.lower().replace(' ', '_')}.pkl"
    joblib.dump(model, filename)
    print(f"  Saved: {filename}")

print("\n=== TRAINING COMPLETE ===")
print("Next: Run 'streamlit run app.py'")