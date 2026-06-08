"""
Central configuration file for project paths and hyperparameters.
"""

import os
from pathlib import Path

# -----------------------------
# BASE DIRECTORIES & MODE TOGGLE
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "1.1 data" 

# 🔥 DASHBOARD TOGGLE: Reads the flag sent by your new Streamlit Tabs
# Defaults to INDISTRIBUTION if run normally outside the dashboard.
DATA_MODE = os.environ.get("DATA_MODE", "INDISTRIBUTION") 

def get_dynamic_paths():
    if DATA_MODE == "EXTERNAL":
        # --- ZERO-DAY CRAWLER DATA ---
        RAW_INPUT_DIR = DATA_DIR / "raw" / "external_validation" / "phishing"
        EXTRACT_DIR = DATA_DIR / "extracted" / "external_validation"
        PROC_DIR = DATA_DIR / "processed_external"
        
        # 🔥 Separate folder External Validation results
        OUT_DIR = BASE_DIR / "1.11 outputs" / "external_validation_results"
    else:
        # --- CHAPTER 4: LAB DATA ---
        RAW_INPUT_DIR = DATA_DIR / "raw" / "in_distribution"
        EXTRACT_DIR = DATA_DIR / "extracted" / "in-distribution"
        PROC_DIR = DATA_DIR / "processed"
        
        # 🔥 Separate folder for In-Distribution results
        OUT_DIR = BASE_DIR / "1.11 outputs" / "in_distribution_results"
        
    return RAW_INPUT_DIR, EXTRACT_DIR, PROC_DIR, OUT_DIR

# -----------------------------
# 🎯 THE MISSING LINE (Restored)
# -----------------------------
# Set the dynamic variables that the rest of your pipeline will use
RAW_IN_DIST_DIR, EXTRACTED_DIR, PROCESSED_DIR, OUTPUT_DIR = get_dynamic_paths()

# Keep for legacy compatibility if older scripts call them
RAW_EXT_VAL_DIR = DATA_DIR / "raw" / "external_validation"
UNIFIED_LABELS_PATH = PROCESSED_DIR / "unified_labels.json"

# -----------------------------
# MODEL / VLLM SETTINGS
# -----------------------------
IMAGE_SIZE = (224, 224)  # Standard for vision models

# 🎯 OPTIMIZED ENSEMBLE THRESHOLD
# Updated from 0.65 to the optimal value found via Youden's J statistic!
DECISION_THRESHOLD = 0.4394 

MAX_TEXT_LENGTH = 512
BATCH_SIZE = 16
NUM_WORKERS = 4
DEVICE = "cuda"  # or "cpu"

# -----------------------------
# UTILITY
# -----------------------------
def ensure_dirs(*paths):
    """Create directories if they do not exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)

def init_project_structure():
    """Initializes all necessary project directories safely based on current mode."""
    ensure_dirs(
        RAW_IN_DIST_DIR,
        EXTRACTED_DIR,
        PROCESSED_DIR,
        OUTPUT_DIR
    )