"""
cross_dataset_test.py
Hybrid evaluation for MultiModal.
"""

import os
import json
import torch
import joblib
import sys
import pandas as pd
import csv
import gc
from pathlib import Path
from tqdm import tqdm

# --- Project Path Setup ---
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "1.2 datasets"))
sys.path.append(str(root_dir / "1.4 models"))
sys.path.append(str(root_dir / "1.5 detection"))

import config
from phishing_dataset import PhishingDataset  # type: ignore
from metrics import calculate_metrics, save_confusion_matrix
from risk_scoring import aggregate_final_risk  # type: ignore
from cross_modal_verifier import calculate_domain_similarity  # type: ignore
from load_vllm import initialize_model_and_processor  # type: ignore
from url_features import extract_lexical_features  # type: ignore
from peft import PeftModel

def load_multimodal_system():
    base_id = "HuggingFaceTB/SmolVLM-Instruct"
    lora_path = root_dir / "1.4 models" / "MultiModal_SmolVLM_LoRA"

    print(f"📦 Loading VLLM from {lora_path}...")
    model, processor = initialize_model_and_processor(base_id)
    model = PeftModel.from_pretrained(model, str(lora_path))
    model.eval()

    rf_path = root_dir / "1.4 models" / "rf_model.joblib"
    print(f"🌲 Loading RF from {rf_path}...")
    rf_model = joblib.load(rf_path)

    return model, processor, rf_model

def run_hybrid_inference(model, processor, rf_model, dataset, name, start_idx=0):
    y_true, y_pred, sample_ids, predicted_brands, unknown_flags = [], [], [], [], []
    from torchvision.transforms import ToPILImage
    from multimodal_prompt import generate_cot_prompt  # type: ignore

    # 🔥 FIXED: Now perfectly obeys config.py
    output_dir = config.OUTPUT_DIR
    details_path = output_dir / "detailed_predictions.csv"
    
    # 🔥 NEW: Path for our raw scores to train the Meta-Classifier and plot ROC
    ensemble_path = output_dir / "ensemble_training_data.csv"
    
    # --- CHECKPOINT SETUP ---
    if start_idx == 0:
        with open(details_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Sample ID", "VLLM Extracted Brand", "Brand Unknown", "Ground Truth", "Model Prediction"])
            
        # 🔥 NEW: Initialize the ensemble headers
        with open(ensemble_path, 'w', newline='', encoding='utf-8') as f_ens:
            ens_writer = csv.writer(f_ens)
            ens_writer.writerow(["Sample ID", "p_vllm", "s_det", "p_rf", "final_risk_score", "Ground Truth", "Model Prediction"])

    # Open both files in append mode so they save incrementally
    with open(details_path, 'a', newline='', encoding='utf-8') as f, \
         open(ensemble_path, 'a', newline='', encoding='utf-8') as f_ens:
         
        writer = csv.writer(f)
        ens_writer = csv.writer(f_ens)

        for i in tqdm(range(start_idx, len(dataset)), desc=f"Evaluating {name} ({config.DATA_MODE})"):
            sample = dataset[i]
            
            current_y_true = int(sample['label'])
            current_sample_id = sample.get('sample_id', f'Sample_{i}')

            # 1. VLLM
            prompt = generate_cot_prompt(sample['url'], sample['html_text'])
            pil_img = ToPILImage()(sample['image'])

            inputs = processor(text=prompt, images=[pil_img], return_tensors="pt").to(config.DEVICE)

            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    repetition_penalty=1.15,
                    temperature=0.1,
                    do_sample=True
                )

            response = processor.batch_decode(
                output[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )[0]

            if '"is_phishing": true' in response.lower():
                p_vllm = 0.9
            elif '"is_phishing": false' in response.lower():
                p_vllm = 0.1
            else:
                p_vllm = 0.5  # uncertain

            try:
                brand = response.split('"brand": "')[1].split('"')[0]
            except:
                brand = "Unknown"

            is_brand_unknown = (brand.strip().lower() == "unknown")
            is_benign = (brand.strip().lower() == "benign") 

            # 2. RF + Deterministic
            p_rf = rf_model.predict_proba(
                pd.DataFrame([extract_lexical_features(sample['url'])])
            )[0][1]

            if is_benign:
                s_det = 0.0 
            else:
                s_det = calculate_domain_similarity(brand, sample['url'])

            # 3. Fusion
            res = aggregate_final_risk(
                p_vllm,
                s_det,
                p_rf,
                is_brand_unknown=is_brand_unknown
            )

            current_y_pred = 1 if res['is_phishing'] else 0
            final_risk = res['final_risk_score']
            
            # --- THE SAFETY CHECKPOINT ---
            gt_text = "PHISHING" if current_y_true == 1 else "LEGITIMATE"
            pred_text = "PHISHING" if current_y_pred == 1 else "LEGITIMATE"
            
            writer.writerow([current_sample_id, brand, is_brand_unknown, gt_text, pred_text])
            f.flush() 
            
            # 🔥 NEW: Save raw data for ROC and Ensemble
            ens_writer.writerow([current_sample_id, p_vllm, s_det, p_rf, final_risk, current_y_true, current_y_pred])
            f_ens.flush()

            # Append to tracking arrays
            y_true.append(current_y_true)
            y_pred.append(current_y_pred)
            sample_ids.append(current_sample_id)
            predicted_brands.append(brand)
            unknown_flags.append(is_brand_unknown)

            # 🔍 Debug (optional, can comment out later)
            print(f"\n[DEBUG] {sample['url']}")
            print(f"Brand: {brand} | Unknown: {is_brand_unknown}")
            print(f"Scores -> VLLM: {p_vllm:.2f}, RF: {p_rf:.2f}, DET: {s_det:.2f}")
            print(f"Final: {res['final_risk_score']} | Verdict: {res['verdict']}")
            print("-" * 50)
            
            # --- NUCLEAR MEMORY FLUSH ---
            del inputs, output, prompt, pil_img, response
            torch.cuda.empty_cache()
            gc.collect()

    return y_true, y_pred, sample_ids, predicted_brands, unknown_flags

def main(start_index=0):
    # 🔥 FIXED: Now perfectly obeys config.py
    output_dir = config.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    model, processor, rf_model = load_multimodal_system()
    dataset = PhishingDataset(processed_dir=config.PROCESSED_DIR)

    # Use a dynamic name for the logs
    dataset_name = "Zero-Day Data" if config.DATA_MODE == "EXTERNAL" else "In-Distribution"
    
    y_true, y_pred, sample_ids, predicted_brands, unknown_flags = run_hybrid_inference(
        model, processor, rf_model, dataset, dataset_name, start_idx=start_index
    )

    # Metrics
    csv_path = str(output_dir / "final_metrics.csv")
    metrics_dict = calculate_metrics(y_true, y_pred, save_csv_path=csv_path)

    save_confusion_matrix(y_true, y_pred, str(output_dir / "cm_id_test.png"))

    import numpy as np

    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return obj

    clean_metrics = {k: convert(v) for k, v in metrics_dict.items()}

    with open(output_dir / "evaluation_report.json", "w") as f:
        json.dump(clean_metrics, f, indent=4)

    print(f"\n✅ Evaluation Chunk Complete! Results saved to: {output_dir}")

if __name__ == "__main__":
    main(start_index=0)