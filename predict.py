import pickle
import os
from feature_engineering import preprocess_input

# Fix paths properly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

# Load models
model = pickle.load(open(os.path.join(MODEL_DIR, "fraud_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb"))
pca = pickle.load(open(os.path.join(MODEL_DIR, "pca.pkl"), "rb"))

def predict_fraud(amount, time, location):
    # Step 1: feature engineering
    features = preprocess_input(amount, time, location)

    # Step 2: scaling
    features_scaled = scaler.transform([features])

    # Step 3: PCA
    features_pca = pca.transform(features_scaled)

    # Step 4: prediction
    prediction = model.predict(features_pca)[0]
    probability = model.predict_proba(features_pca)[0][1]

    return prediction, probability