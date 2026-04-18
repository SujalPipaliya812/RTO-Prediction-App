import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import joblib

DATA_PATH = '/Users/sujalpipaliya/data_rto/data/FINAL_COMBINED_DATASET_FOR_DEEP_LEARNING.csv'
ARTIFACT_DIR = '/Users/sujalpipaliya/data_rto/models'
TENSOR_DIR = '/Users/sujalpipaliya/data_rto/data/preprocessed_tensors'

os.makedirs(ARTIFACT_DIR, exist_ok=True)
os.makedirs(TENSOR_DIR, exist_ok=True)

def main():
    print("--- ⚙️ PHASE 1: Data Preprocessing (Isolated Module) ---")
    
    # 1. Load dataset
    print("Loading Raw Combined DataFrame...")
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    
    # 2. Missing Value Imputation
    for c in df.columns:
        if c != 'rto_label' and c != 'Pincode':
            if df[c].dtype == 'object':
                df[c] = df[c].fillna('Unknown')
            else:
                df[c] = df[c].fillna(-1)
                
    # 3. Features & Target Split
    y = df['rto_label'].values
    X = df.drop(['rto_label', 'Pincode'], axis=1)
    
    # 4. Neural Network One-Hot Encoding
    print("Applying One-Hot Tensor Morphing...")
    cat_cols = [c for c in X.columns if X[c].dtype == 'object']
    X = pd.get_dummies(X, columns=cat_cols, dtype=float)
    
    # Validation Export ensuring features map rigidly
    columns_list = list(X.columns)
    joblib.dump(columns_list, os.path.join(ARTIFACT_DIR, 'feature_columns.pkl'))
    
    # 5. Train/Test Math Split (80/20)
    print("Splitting Train/Test logic natively...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 6. Apply limits using Robust Scaler
    print("Applying Bounds and generating Serial Scaler...")
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR, 'robust_scaler.pkl'))
    
    # 7. Extract Arrays to disk.
    print("Serializing Processed Tensors to Hard Drive...")
    np.save(os.path.join(TENSOR_DIR, 'X_train.npy'), X_train_s)
    np.save(os.path.join(TENSOR_DIR, 'X_test.npy'), X_test_s)
    np.save(os.path.join(TENSOR_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(TENSOR_DIR, 'y_test.npy'), y_test)
    
    print(f"✅ Data Engineering Complete! Processed arrays pushed to {TENSOR_DIR}/")

if __name__ == "__main__":
    main()
