"""
train_ensemble.py

Implements a Stacking Ensemble Meta-Learner for MultiModal.
This script trains a Logistic Regression meta-classifier to optimally weight 
the outputs of the VLLM, Random Forest, and Deterministic validation layers.

Meta-Learning Logic:
The ensemble resolves conflicts by treating the base model outputs as features 
in a new latent space. Logistic Regression learns a decision boundary that 
minimizes log-loss, effectively identifying which 'expert' (model) is most 
statistically reliable for specific risk profiles.
"""

import pandas as pd
import joblib
import os
import sys
from pathlib import Path
from typing import Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

# --- Project Path Setup ---
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

def load_and_preprocess(file_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Loads base model predictions and extracts feature/target sets.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Prediction data not found at {file_path}. "
                                "Ensure you have run evaluation on the validation set first.")
    
    df = pd.read_csv(file_path)
    
    # Define feature space using the exact columns from our Phase 4 evaluation
    feature_cols = ['p_vllm', 's_det', 'p_rf']
    X = df[feature_cols]
    y = df['Ground Truth']
    
    return X, y

def train_meta_learner(X: pd.DataFrame, y: pd.Series) -> LogisticRegression:
    """
    Trains the Logistic Regression meta-model.
    """
    # Split for internal validation of the ensemble itself
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"[*] Training Meta-Learner on {len(X_train)} samples...")
    
    # Logistic Regression with L2 regularization to prevent overfitting to base models
    meta_model = LogisticRegression(
        penalty='l2',
        C=1.0,
        solver='lbfgs',
        class_weight='balanced'
    )
    
    meta_model.fit(X_train, y_train)
    
    # Validation
    preds = meta_model.predict(X_val)
    print("\n--- Meta-Learner Performance ---")
    print(f"Ensemble Accuracy: {accuracy_score(y_val, preds):.4f}")
    print(f"Ensemble F1-Score: {f1_score(y_val, preds):.4f}")
    print("\nFeature Importances (Coefficients):")
    for name, coef in zip(X.columns, meta_model.coef_[0]):
        print(f" - {name}: {coef:.4f}")
    
    return meta_model

def main():
    # Target our actual project directories
    input_csv = root_dir / "1.11 outputs" / "predictions" / "ensemble_training_data.csv"
    output_model_dir = root_dir / "1.4 models"
    output_model_path = output_model_dir / "meta_model.joblib"
    
    output_model_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 1. Load data
        X, y = load_and_preprocess(input_csv)
        
        # 2. Train meta-classifier
        ensemble_model = train_meta_learner(X, y)
        
        # 3. Serialize model
        joblib.dump(ensemble_model, output_model_path)
        print(f"\n[+] Meta-model successfully saved to {output_model_path}")
        
    except Exception as e:
        print(f"[!] Error training ensemble: {e}")

if __name__ == "__main__":
    main()
    