"""
train_rf.py

Loads the pre-extracted lexical features CSV and trains a Random Forest classifier.
Saves the trained model to the '1.4 models' directory for the MultiModal combiner.
"""

import sys
import joblib
import logging
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# --- Setup Paths ---
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
import config

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

def train_random_forest():
    print("🚀 STEP 1: Loading Pre-computed Feature Matrix...")
    
    csv_path = config.PROCESSED_DIR / "rf_url_features.csv"
    
    if not csv_path.exists():
        logging.error(f"Feature CSV not found at {csv_path}!")
        logging.error("Please run 'url_features.py' first to generate the dataset.")
        return

    # Load the data
    df = pd.read_csv(csv_path)
    print(f"   Found {len(df)} samples ready for training.")
    
    # Separate features (X) and labels (y)
    # We drop 'sample_id' because AI shouldn't learn from random filenames
    y = df['label']
    X = df.drop(columns=['sample_id', 'label'])
    
    print("\n🚀 STEP 2: Training the Random Forest...")
    
    # Tiny dataset safeguard for your current 10-sample test batch
    if len(X) < 10:
        print("   ⚠️ Tiny dataset detected. Skipping train/test split for testing purposes.")
        X_train, X_test = X, X
        y_train, y_test = y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
    # Initialize the Random Forest (100 Decision Trees working together)
    # 🔥 FIX: Added class_weight='balanced' to aggressively penalize False Negatives
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10, 
        class_weight='balanced', 
        random_state=42
    )
    rf_model.fit(X_train, y_train)
    
    print("\n🚀 STEP 3: Evaluating Model Accuracy...")
    y_pred = rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"   ✅ Accuracy: {acc * 100:.2f}%\n")
    
    # Only print the detailed report if we have both Legitimate and Phishing samples in the test set
    if len(set(y_test)) > 1:
        print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))
    
    print("🚀 STEP 4: Saving Model to Armory...")
    # Target the '1.4 models' directory
    save_dir = root_dir / "1.4 models"
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / "rf_model.joblib"
    
    # Export the trained model to a file
    joblib.dump(rf_model, model_path)
    print(f"   💾 Success! Model saved to: {model_path}")

if __name__ == "__main__":
    try:
        # Ensure our base folders exist just in case
        config.init_project_structure()
        train_random_forest()
    except Exception as e:
        print(f"\n❌ Training crashed: {e}")