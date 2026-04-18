import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers, optimizers # type: ignore
from sklearn.metrics import accuracy_score, classification_report

ARTIFACT_DIR = '/Users/sujalpipaliya/data_rto/models'
TENSOR_DIR = '/Users/sujalpipaliya/data_rto/data/preprocessed_tensors'

os.makedirs(ARTIFACT_DIR, exist_ok=True)

def main():
    print("--- 🧠 PHASE 2: Neural Network Execution (Isolated Module) ---")
    
    # 1. Load the pristine scaled tensors
    try:
        print("Ingesting Numpy Tensors...")
        X_train_s = np.load(os.path.join(TENSOR_DIR, 'X_train.npy'))
        X_test_s = np.load(os.path.join(TENSOR_DIR, 'X_test.npy'))
        y_train = np.load(os.path.join(TENSOR_DIR, 'y_train.npy'))
        y_test = np.load(os.path.join(TENSOR_DIR, 'y_test.npy'))
    except FileNotFoundError:
        print("❌ CRITICAL ERROR: Numpy Tensors not found! Ensure rto_preprocess.py is run first.")
        return

    # 2. Architecting the 50-Node Deep Learning Model
    print("Architecting Deep Neural Topology...")
    model = models.Sequential([
        layers.Input(shape=(X_train_s.shape[1],)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    # 3. Model Compiler
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # 4. Training
    print("Igniting Keras fit iterations over 25 Epochs...")
    model.fit(X_train_s, y_train, epochs=25, batch_size=256, validation_data=(X_test_s, y_test), verbose=0)
    
    # 5. Evaluate Neural Network
    print("Evaluating Neural Logic Mapping...")
    preds = (model.predict(X_test_s, verbose=0).flatten() > 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    
    # 6. Console Report Generation
    print(f"\n--- 🎯 VALIDATED MATRICES ---")
    print(f"Isolated Model Application Accuracy: {acc:.4f}")
    print("\nClassification Structure Check:")
    print(classification_report(y_test, preds))
    
    # 7. Model Serialization
    model.save(os.path.join(ARTIFACT_DIR, 'e2e_rto_dl_model.h5'))
    print(f"\n✅ Brain Successfully Checkpointed inside {ARTIFACT_DIR}/e2e_rto_dl_model.h5")

if __name__ == "__main__":
    main()
