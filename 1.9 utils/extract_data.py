import zipfile
import shutil
import logging
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import sys

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def extract_zip_files(raw_dir: Path, extracted_base: Path) -> None:
    zip_files = list(raw_dir.rglob("*.zip"))
    
    if not zip_files:
        logging.warning(f"No zip files found in {raw_dir}")
        return

    # 🔥 Tell the user exactly which strategy is being used!
    if config.DATA_MODE == "EXTERNAL":
        logging.info("🚀 EXTERNAL MODE: Using 'Deep Extraction' (Evaluating all zero-day campaign variants)...")
    else:
        logging.info("🚀 IN-DISTRIBUTION MODE: Using 'Brand De-duplication' (Strict 1-sample-per-brand undersampling)...")

    total_extracted = 0

    for zip_path in tqdm(zip_files, desc="Extracting Zips", unit="zip"):
        base_name = zip_path.stem 
        category = "phishing" if "phishing" in zip_path.parts else "benign"
        
        target_meta_dir = extracted_base / category / "metadata"
        target_img_dir = extracted_base / category / "screenshot"
        
        target_meta_dir.mkdir(parents=True, exist_ok=True)
        target_img_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                members = zip_ref.namelist()
                
                # ==========================================
                # STRATEGY 1: DEEP EXTRACTION (CHAPTER 5)
                # ==========================================
                if config.DATA_MODE == "EXTERNAL":
                    samples = defaultdict(dict)
                    for m in members:
                        parts = m.split('/')
                        if len(parts) >= 2: 
                            hash_dir = parts[-2] 
                            if "add_info" in m.lower() and m.endswith(('.json', '.jason')):
                                samples[hash_dir]['json'] = m
                            elif "screenshot" in m.lower() and m.endswith(('.png', '.jpg')):
                                samples[hash_dir]['img'] = m

                    for hash_dir, files in samples.items():
                        if 'json' in files and 'img' in files:
                            out_name = f"{base_name}_{hash_dir}"
                            with zip_ref.open(files['json']) as src, open(target_meta_dir / f"{out_name}.json", "wb") as dst:
                                shutil.copyfileobj(src, dst)
                            with zip_ref.open(files['img']) as src, open(target_img_dir / f"{out_name}.png", "wb") as dst:
                                shutil.copyfileobj(src, dst)
                            total_extracted += 1

                # ==========================================
                # STRATEGY 2: BRAND DE-DUPLICATION (CHAPTER 4)
                # ==========================================
                else:
                    # The "Claw Machine" method: grab the very first pair it finds and ignore the rest
                    json_file = next((m for m in members if "add_info" in m.lower() and m.endswith(('.json', '.jason'))), None)
                    img_file = next((m for m in members if "screenshot" in m.lower() and m.endswith(('.png', '.jpg'))), None)

                    if json_file and img_file:
                        out_name = base_name # Just the brand name
                        with zip_ref.open(json_file) as src, open(target_meta_dir / f"{out_name}.json", "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        with zip_ref.open(img_file) as src, open(target_img_dir / f"{out_name}.png", "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        total_extracted += 1

        except Exception as e:
            logging.error(f"Error in {zip_path.name}: {e}")
            
    logging.info(f"✅ Extraction complete! Successfully handled {total_extracted} samples.")

if __name__ == "__main__":
    config.init_project_structure()
    extract_zip_files(config.RAW_IN_DIST_DIR, config.EXTRACTED_DIR)