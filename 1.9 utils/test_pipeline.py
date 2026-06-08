"""
test_pipeline.py

An end-to-end integration test for the MultiModal data and traditional ML pipeline.
Runs extraction, preprocessing, feature engineering, dataset loading, and RF training in sequence.
"""

import sys
import logging
from pathlib import Path

# --- Add ALL project folders to path automatically ---
root_dir = Path(__file__).resolve().parent 
sys.path.append(str(root_dir))

# This dynamically looks at your folders (1.2 datasets, 1.3 preprocessing, 1.4 models, etc.)
# and automatically adds all of them to Python's search path.
for folder in root_dir.iterdir():
    if folder.is_dir() and folder.name[0].isdigit():
        sys.path.append(str(folder))

import config

# Import our custom MultiModal pipeline modules
from extract_data import extract_zip_files # type: ignore
from preprocess_pipeline import run_preprocessing_pipeline # type: ignore
from url_features import build_feature_dataset # type: ignore
from phishing_dataset import PhishingDataset # type: ignore
from train_rf import train_random_forest # type: ignore

# Setup logging for the test script
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

def run_integration_test():
    print("\n" + "="*50)
    print("🚀 MULTIMODAL PIPELINE INTEGRATION TEST")
    print("="*50)

    # Make sure all directories exist before we start routing files
    config.init_project_structure()

    print("\n[STEP 1/5] Testing Data Extraction...")
    try:
        extract_zip_files(config.RAW_IN_DIST_DIR, config.EXTRACTED_DIR)
        print("✅ Extraction module passed.")
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return

    print("\n[STEP 2/5] Testing Preprocessing Pipeline (HTML & Images)...")
    try:
        run_preprocessing_pipeline(config.EXTRACTED_DIR, config.PROCESSED_DIR)
        print("✅ Preprocessing module passed.")
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return

    print("\n[STEP 3/5] Testing URL Feature Extraction...")
    try:
        output_csv = config.PROCESSED_DIR / "rf_url_features.csv"
        build_feature_dataset(config.PROCESSED_DIR, output_csv)
        print("✅ Feature extraction module passed.")
    except Exception as e:
        print(f"❌ Feature extraction failed: {e}")
        return

    print("\n[STEP 4/5] Testing PyTorch Dataset Loader...")
    try:
        dataset = PhishingDataset(processed_dir=config.PROCESSED_DIR)
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"✅ Dataset loader passed. (Test Sample: {sample['sample_id']}, Label: {sample['label']})")
        else:
            print("⚠️ Dataset loaded, but it is empty. Check your processed folders.")
    except Exception as e:
        print(f"❌ Dataset loading failed: {e}")
        return

    print("\n[STEP 5/5] Testing Random Forest Training...")
    try:
        # train_random_forest() automatically looks for the CSV we generated in Step 3
        train_random_forest()
        print("✅ RF Training module passed.")
    except Exception as e:
        print(f"❌ RF Training failed: {e}")
        return

    print("\n" + "="*50)
    print("🏆 ALL SYSTEMS GO! The MultiModal pipeline is fully operational.")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_integration_test()