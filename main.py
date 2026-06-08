"""
main.py - MultiModal Master Controller

The central execution hub for the MultiModal Phishing Detection system.
Manages the pipeline phases: Data Prep, RF Training, VLLM Fine-tuning, 
Cross-Dataset Evaluation, and Forensic Auditing.
"""

import argparse
import logging
import sys
import os
from pathlib import Path
import io

# --- MEMORY FIX 1: Expandable Segments ---
# Forces PyTorch to handle the 4GB VRAM much more efficiently 
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Fix Windows Emoji Display 
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# --- Dynamic Path Configuration ---
root_dir = Path(__file__).resolve().parent
sys.path.append(str(root_dir))

# Automatically add all numbered project folders to Python's search path
for folder in root_dir.iterdir():
    if folder.is_dir() and folder.name[0].isdigit():
        sys.path.append(str(folder))

import config

# Setup global logging
log_dir = root_dir / "1.11 outputs"
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_dir / "pipeline.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

def run_data_prep():
    """PHASE 1: Extract, Preprocess, and Feature Engineer the Dataset."""
    logging.info(f"🚀 PHASE 1: Starting MultiModal Data Preparation ({config.DATA_MODE} Mode)...")
    
    from extract_data import extract_zip_files # type: ignore
    from preprocess_pipeline import run_preprocessing_pipeline # type: ignore
    from url_features import build_feature_dataset # type: ignore

    config.init_project_structure()
    
    logging.info("Step 1.1: Extracting nested ZIP archives...")
    extract_zip_files(config.RAW_IN_DIST_DIR, config.EXTRACTED_DIR)
    
    logging.info("Step 1.2: Cleaning HTML and optimizing screenshots...")
    run_preprocessing_pipeline(config.EXTRACTED_DIR, config.PROCESSED_DIR)
    
    logging.info("Step 1.3: Generating Lexical Feature Matrix (CSV)...")
    output_csv = config.PROCESSED_DIR / "rf_url_features.csv"
    build_feature_dataset(config.PROCESSED_DIR, output_csv)
    
    logging.info("✅ Data Preparation Complete.")

def run_rf_training():
    """PHASE 2: Train the Traditional Machine Learning Baseline."""
    logging.info("🚀 PHASE 2: Training Random Forest Classifier...")
    from train_rf import train_random_forest # type: ignore
    train_random_forest()

def run_vllm_training():
    """PHASE 3: Execute 4-bit LoRA Fine-tuning on SmolVLM."""
    logging.info("🚀 PHASE 3: Starting SmolVLM Fine-tuning (RTX 3070 Optimized)...")
    from train_vllm import run_lora_finetuning # type: ignore
    run_lora_finetuning()

def run_evaluation(start_index=0):
    """PHASE 4: Full MultiModal System Testing (Hybrid Fusion)."""
    logging.info(f"🚀 PHASE 4: Running Cross-Dataset Evaluation & Metrics ({config.DATA_MODE} Mode)...")
    from cross_dataset_test import main as eval_main # type: ignore
    eval_main(start_index)

def run_audit(sample_idx: int):
    """PHASE 5: Qualitative Interpretability Audit (Reasoning + Grad-CAM)."""
    logging.info(f"🚀 PHASE 5: Auditing Sample Index {sample_idx}...")
    
    import torch
    from torchvision.transforms import ToPILImage
    from peft import PeftModel
    
    from phishing_dataset import PhishingDataset # type: ignore
    from load_vllm import initialize_model_and_processor # type: ignore
    from reasoning_output import extract_clean_reasoning # type: ignore
    from gradcam_visualization import generate_gradcam_heatmap, save_blended_heatmap # type: ignore
    from multimodal_prompt import generate_cot_prompt # type: ignore

    # 1. Load System
    lora_path = root_dir / "1.4 models" / "MultiModal_SmolVLM_LoRA"
    model, processor = initialize_model_and_processor()
    
    # --- MEMORY FIX 2: is_trainable=False and model.eval() ---
    model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False).to(config.DEVICE)
    model.eval()
    
    # 2. Grab Sample
    ds = PhishingDataset(processed_dir=config.PROCESSED_DIR)
    if sample_idx >= len(ds):
        logging.error(f"Sample index {sample_idx} out of range (Dataset size: {len(ds)})")
        return
        
    sample = ds[sample_idx]
    
    # 3. Generate Reasoning
    prompt = generate_cot_prompt(sample['url'], sample['html_text'])
    
    # 🔥 THE PREFILL TRICK
    if "<|assistant|>" in prompt:
        prompt = prompt.replace("<|assistant|>", "<|assistant|>\n1. BRAND IDENTIFIED:")
        
    pil_img = ToPILImage()(sample['image'])
    inputs = processor(text=prompt, images=[pil_img], return_tensors="pt").to(config.DEVICE)
    
    # 🔥 OPTIMIZED DECODING
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=128,
            temperature=0.1,
            repetition_penalty=1.15,
            do_sample=True
        )
    
    new_tokens = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    response = "1. BRAND IDENTIFIED: " + new_tokens
    
    extract_clean_reasoning(response, sample['sample_id'], sample['label'])
    
    # 4. Generate Visual Heatmap
    import gc
    
    audit_dir = config.OUTPUT_DIR / "visualizations"
    audit_dir.mkdir(parents=True, exist_ok=True)
    viz_path = audit_dir / f"audit_viz_{sample['sample_id']}.png"

    if viz_path.exists():
        try:
            viz_path.unlink()
        except PermissionError:
            logging.error(f"❌ WINDOWS ERROR: Cannot overwrite {viz_path.name}. Close the image and try again!")
            return

    # 🔥 FIX 2: Nuclear Memory Flush (Delete the massive HTML inputs!)
    del out, response, new_tokens, inputs, prompt
    torch.cuda.empty_cache()
    gc.collect()
    
    logging.info("🧠 Shrinking image and generating Grad-CAM to protect 8GB VRAM...")
    
    # 🔥 THE ASPECT RATIO KILLER: Force a strict 512x512 square.
    # This prevents tall webpages from generating thousands of vertical tokens.
    pil_img_small = pil_img.resize((512, 512)) 
    
    lightweight_prompt = "<|user|>\n<image>\nLocate the brand logos and phishing indicators in this image.\n<|assistant|>"
    lightweight_inputs = processor(text=lightweight_prompt, images=[pil_img_small], return_tensors="pt").to(config.DEVICE)
    
    # 🔥 FIX 4: 16-bit Mixed Precision
    with torch.autocast(device_type=config.DEVICE, dtype=torch.float16):
        heatmap = generate_gradcam_heatmap(model, lightweight_inputs)
    
    # Save using the small image so the heatmap dimensions match perfectly
    save_blended_heatmap(pil_img_small, heatmap, str(viz_path))
    
    logging.info(f"✅ Audit Complete. Check '{audit_dir}' for heatmaps.")

if __name__ == "__main__":
    config.init_project_structure()

    parser = argparse.ArgumentParser(description="MultiModal Phishing Detection System")
    parser.add_argument(
        "--phase", 
        choices=["prep", "train-rf", "train-vllm", "test", "audit"], 
        required=True,
        help="Pipeline phase to execute."
    )
    parser.add_argument("--sample", type=int, default=0, help="Index for forensic audit.")
    parser.add_argument("--start_index", type=int, default=0, help="Resume evaluation from this sample index.")
    parser.add_argument("--force", action="store_true", help="Force execution even if files exist.")

    args = parser.parse_args()

    processed_data_dir = config.PROCESSED_DIR
    rf_model_path = root_dir / "1.4 models" / "rf_model.joblib"
    vllm_lora_path = root_dir / "1.4 models" / "MultiModal_SmolVLM_LoRA" / "adapter_config.json"
    evaluation_path = config.OUTPUT_DIR / "final_metrics.csv"

    try:
        if args.phase == "prep":
            if not args.force and processed_data_dir.exists() and any(processed_data_dir.iterdir()):
                logging.info("⚡ SKIPPED: Data Prep already completed. Found existing processed files.")
            else:
                run_data_prep()

        elif args.phase == "train-rf":
            if not args.force and rf_model_path.exists():
                logging.info(f"⚡ SKIPPED: Random Forest already trained. Found at {rf_model_path.name}.")
            else:
                run_rf_training()

        elif args.phase == "train-vllm":
            if not args.force and vllm_lora_path.exists():
                logging.info("⚡ SKIPPED: VLLM already fine-tuned. Safe to proceed to Evaluation.")
            else:
                run_vllm_training()

        elif args.phase == "test":
            if not args.force and evaluation_path.exists() and args.start_index == 0:
                logging.info(f"⚡ SKIPPED: Evaluation already completed. Found metrics at {evaluation_path}.")
            else:
                run_evaluation(args.start_index)

        elif args.phase == "audit":
            run_audit(args.sample)

    except Exception as e:
        logging.error(f"FATAL ERROR in phase {args.phase}: {e}")
        sys.exit(1)