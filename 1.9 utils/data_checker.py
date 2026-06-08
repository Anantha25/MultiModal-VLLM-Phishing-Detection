import os
import shutil
from pathlib import Path

# The root of your crawler data
BASE_DIR = Path("1.1 data/raw/external_validation/phishing")

def clean_and_package_data():
    if not BASE_DIR.exists():
        print(f"Folder not found: {BASE_DIR}")
        return

    print("="*60)
    print("🕷️ PHASE 1: SANITIZING & REFORMATTING CRAWLER DATA")
    print("="*60)

    deleted_count = 0
    zipped_count = 0

    for letter_dir in BASE_DIR.iterdir():
        if not letter_dir.is_dir():
            continue

        for brand_dir in list(letter_dir.iterdir()):
            if not brand_dir.is_dir():
                continue

            # --- STEP A: VALIDATION ---
            all_files = [f.name.lower() for f in brand_dir.rglob("*") if f.is_file()]
            
            has_image = any('screenshot' in name or name.endswith(('.png', '.jpg', '.jpeg')) for name in all_files)
            has_html = any('sourse' in name or 'source' in name or name.endswith('.html') for name in all_files)
            has_json = any('info' in name or 'json' in name or 'jason' in name for name in all_files)

            if not (has_image and has_html and has_json):
                print(f"   [DELETED] Incomplete sample: {letter_dir.name}/{brand_dir.name}")
                shutil.rmtree(brand_dir)
                deleted_count += 1
            
            # --- STEP B: FORMATTING & ZIPPING (WITH COLLISION AVOIDANCE) ---
            else:
                clean_brand_name = brand_dir.name.replace("..zip", "").replace(".zip", "")
                
                # We create a temporary path to avoid overwriting folders with the same name
                temp_zip_path = letter_dir / f"{clean_brand_name}_temp"
                final_zip_path = letter_dir / f"{clean_brand_name}.zip"

                print(f"   [ZIPPING] {letter_dir.name}/{brand_dir.name} -> {clean_brand_name}.zip")
                
                # 1. Compress into the temp file (make_archive automatically adds '.zip')
                shutil.make_archive(str(temp_zip_path), 'zip', str(brand_dir))
                
                # 2. Safely delete the original uncompressed crawler folder
                shutil.rmtree(brand_dir)
                
                # 3. Rename the temp file to the final clean name
                os.rename(f"{temp_zip_path}.zip", final_zip_path)
                
                zipped_count += 1

    print("="*60)
    print("✅ DATA PREPARATION COMPLETE!")
    print(f"   Removed {deleted_count} incomplete samples.")
    print(f"   Successfully packaged {zipped_count} thesis-ready samples.")
    print("Your external_validation folder is now an exact clone of in_distribution.")
    print("="*60)

if __name__ == "__main__":
    clean_and_package_data()