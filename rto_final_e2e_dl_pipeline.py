import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers, optimizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Using ONLY the single, combined CSV dataset
DATA_PATH = '/Users/sujalpipaliya/data_rto/data/FINAL_COMBINED_DATASET_FOR_DEEP_LEARNING.csv'
ARTIFACT_DIR = 'models'
os.makedirs(ARTIFACT_DIR, exist_ok=True)

def main():
    print("--- 🚀 Initializing Deep Learning Pipeline (NATIVE SINGLE CSV) ---")
    
    # 1. Load the fully combined dataset directly! No merging needed.
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    
    # Handle NaNs from the external join just in case
    for c in df.columns:
        if c != 'rto_label' and c != 'Pincode':
            if df[c].dtype == 'object':
                df[c] = df[c].fillna('Unknown')
            else:
                df[c] = df[c].fillna(-1)
    
    print("--- 🛠️ PHASE 3: Data Preprocessing ---")
    y = df['rto_label'].values
    X = df.drop(['rto_label', 'Pincode'], axis=1)
    
    # One-Hot Encoding for Neural Networks
    cat_cols = [c for c in X.columns if X[c].dtype == 'object']
    X = pd.get_dummies(X, columns=cat_cols, dtype=float)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    print("--- 🧠 PHASE 4: Deep Learning Training ---")
    model = models.Sequential([
        layers.Input(shape=(X_train_s.shape[1],)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Train
    model.fit(X_train_s, y_train, epochs=25, batch_size=256, validation_data=(X_test_s, y_test), verbose=0)
    
    # Evaluate
    preds = (model.predict(X_test_s, verbose=0).flatten() > 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    
    print(f"\n--- 🎯 FINAL PIPELINE METRICS ---")
    print(f"Deep Learning Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    
    # Save artifacts
    model.save(os.path.join(ARTIFACT_DIR, 'e2e_rto_dl_model.h5'))
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR, 'robust_scaler.pkl'))
    columns_list = list(X.columns)
    joblib.dump(columns_list, os.path.join(ARTIFACT_DIR, 'feature_columns.pkl'))
    print(f"\n✅ All End-to-End Artifacts saved in {ARTIFACT_DIR}/")

if __name__ == "__main__":
    main()
