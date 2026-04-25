# =========================================
# CREDIT CARD FRAUD DETECTION (PRODUCTION)
# WITH KAGGLE DATASET DOWNLOAD
# =========================================

import os
import pandas as pd
import numpy as np
import pickle
import shutil
import kagglehub

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE

# -------------------------------
# PATHS
# -------------------------------
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "creditcard_2023.csv")
MODEL_DIR = "models"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------
# DOWNLOAD DATASET (RUN ONCE)
# -------------------------------
if not os.path.exists(DATA_PATH):
    print("📥 Downloading dataset from Kaggle...")

    path = kagglehub.dataset_download(
        "nelgiriyewithana/credit-card-fraud-detection-dataset-2023"
    )

    print("Downloaded to:", path)

    # Copy CSV file into data folder
    for file in os.listdir(path):
        if file.endswith(".csv"):
            source = os.path.join(path, file)
            shutil.copy(source, DATA_PATH)
            print("✅ Dataset saved to:", DATA_PATH)
else:
    print("✅ Dataset already exists. Skipping download.")

# -------------------------------
# LOAD DATA
# -------------------------------
print("\n📥 Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)

# Drop ID if exists
if "id" in df.columns:
    df = df.drop("id", axis=1)

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
print("\n⚙️ Creating features...")

# Simulate real-world inputs
df["Time_Hour"] = (df.index % 24)        # simulate hour
df["Location"] = (df.index % 4)          # simulate location

X = df[["Amount", "Time_Hour", "Location"]]
y = df["Class"]

# -------------------------------
# TRAIN-TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", X_train.shape)
print("Test :", X_test.shape)

# -------------------------------
# HANDLE IMBALANCE
# -------------------------------
print("\n⚖️ Applying SMOTE...")

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("After SMOTE:", X_train_res.shape)

# -------------------------------
# SCALING
# -------------------------------
print("\n📏 Scaling data...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# PCA
# -------------------------------
print("\n🔄 Applying PCA...")

pca = PCA(n_components=3, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# -------------------------------
# MODEL TRAINING
# -------------------------------
print("\n🤖 Training model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_pca, y_train_res)

# -------------------------------
# EVALUATION
# -------------------------------
print("\n📊 Evaluating model...")

y_pred = model.predict(X_test_pca)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------
# SAVE ARTIFACTS
# -------------------------------
print("\n💾 Saving model files...")

pickle.dump(model, open(os.path.join(MODEL_DIR, "fraud_model.pkl"), "wb"))
pickle.dump(scaler, open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb"))
pickle.dump(pca, open(os.path.join(MODEL_DIR, "pca.pkl"), "wb"))

print("✅ All files saved in /models")

# -------------------------------
# DONE
# -------------------------------
print("\n🚀 Training pipeline completed successfully!")