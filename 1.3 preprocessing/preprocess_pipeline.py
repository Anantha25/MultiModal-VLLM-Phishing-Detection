"""
preprocessing_pipeline.py

Preprocessing pipeline for MultiModal phishing detection.
Handles URL normalization, HTML cleaning, Image optimization, 
and routes data from 'extracted' staging to 'processed' directories.
"""

import json
import re
import logging
import sys
from typing import Union
from urllib.parse import urlparse
from pathlib import Path
import idna

from bs4 import BeautifulSoup
from PIL import Image
from tqdm import tqdm

# Add the parent directory to Python's path so it can find config.py
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# -----------------------------
# 1. TEXT & URL UTILITIES
# -----------------------------
def process_url(url: str) -> str:
    """Normalize URL: punycode → Unicode, strip protocol/www."""
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc or parsed.path
        domain = re.sub(r"^www\.", "", domain)
        try:
            domain = idna.decode(domain)
        except Exception:
            pass
        return domain.lower().strip("/")
    except Exception as e:
        logging.error(f"Failed to process URL '{url}': {e}")
        return ""

def clean_html(html_string: str) -> str:
    """Clean HTML: remove scripts/styles/nav/footer, extract visible text."""
    if not html_string:
        return ""
    try:
        soup = BeautifulSoup(html_string, "html.parser")
        for tag in soup(["script", "style", "header", "footer", "nav"]):
            tag.decompose()
        for tag in soup.find_all(True):
            tag.attrs = {k: v for k, v in tag.attrs.items() if k != "style"}
        
        text = soup.get_text(separator=" ")
        return re.sub(r"\s+", " ", text).strip()
    except Exception as e:
        logging.error(f"Failed to clean HTML: {e}")
        return ""


# -----------------------------
# 2. IMAGE PROCESSING
# -----------------------------
def process_image_for_saving(image_path: Union[str, Path], save_path: Path) -> bool:
    """Load, convert to RGB, CROP to fix visual blindness, resize, and save as JPEG."""
    try:
        with Image.open(image_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            
            # --- THE CROP FIX: Capture "Above the Fold" content ---
            width, height = img.size
            crop_box = (0, 0, width, min(height, 800))
            img = img.crop(crop_box)
            
            # Resize the cropped image safely
            if hasattr(config, 'IMAGE_SIZE'):
                img = img.resize(config.IMAGE_SIZE, Image.Resampling.LANCZOS)
            else:
                img = img.resize((512, 512), Image.Resampling.LANCZOS)
                
            img.save(save_path, "JPEG", quality=85)
            return True
    except Exception as e:
        logging.error(f"Failed to process image at {image_path}: {e}")
        return False


# -----------------------------
# 3. THE MAIN PIPELINE ROUTER
# -----------------------------
def run_preprocessing_pipeline(extracted_base: Path, processed_base: Path):
    """Iterates through extracted data, applies cleaning, and saves to processed."""
    categories = ["benign", "phishing"]
    
    # 🔥 DYNAMIC MODE DETECTION
    # This prevents the "double folder" or "wrong folder" error
    #mode_folder = "external_validation" if config.DATA_MODE == "EXTERNAL" else "in_distribution"
    
    for category in categories:
        logging.info(f"⚙️ Applying MultiModal preprocessing to {category} data ({config.DATA_MODE} mode)...")
        
        # Define Input Paths (Now Mode-Aware)
        in_meta_dir = extracted_base / category / "metadata"
        in_img_dir = extracted_base / category / "screenshot"
        
        # Define Output Paths
        out_html_dir = processed_base / category / "cleaned_html"
        out_img_dir = processed_base / category / "processed_image"
        
        # Ensure outputs exist
        out_html_dir.mkdir(parents=True, exist_ok=True)
        out_img_dir.mkdir(parents=True, exist_ok=True)
        
        # Process files based on the JSON metadata available
        meta_files = list(in_meta_dir.glob("*.json"))
        
        if not meta_files:
            logging.warning(f"No metadata files found in {in_meta_dir}. Skipping.")
            continue

        for meta_path in tqdm(meta_files, desc=f"Cleaning {category}", unit="sample"):
            base_name = meta_path.stem
            img_path = in_img_dir / f"{base_name}.png"
            
            # Target output paths
            target_json = out_html_dir / f"{base_name}.json"
            target_img = out_img_dir / f"{base_name}.jpg"
            
            # Skip if already processed (unless --force is used in main.py)
            if target_json.exists() and target_img.exists():
                continue
            
            # --- PROCESS METADATA & TEXT ---
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Crawler handles: support both lowercase and capitalized keys
                raw_url = data.get("Url", data.get("url", ""))
                raw_html = data.get("Html", data.get("html", ""))
                
                if raw_url:
                    data["clean_url"] = process_url(raw_url)
                if raw_html:
                    data["clean_text"] = clean_html(raw_html)
                    
                with open(target_json, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=4)
            except Exception as e:
                logging.error(f"Failed to process metadata for {base_name}: {e}")
                continue 

            # --- PROCESS IMAGE ---
            if img_path.exists():
                process_image_for_saving(img_path, target_img)
            else:
                logging.warning(f"Image missing for {base_name}: Expected {img_path}")

    logging.info("✅ MultiModal Preprocessing complete! Data ready for PyTorch.")

if __name__ == "__main__":
    config.init_project_structure()
    # config.EXTRACTED_DIR and config.PROCESSED_DIR are dynamic based on DATA_MODE
    run_preprocessing_pipeline(config.EXTRACTED_DIR, config.PROCESSED_DIR)