"""
live_inference.py - Single Sample Demo Scanner
Runs the VLLM Audit and Grad-CAM on a user-provided screenshot and/or URL.
Includes a strict timeout safety net for Grad-CAM generation, with an option to disable it.
"""
import argparse
import json
import torch
import gc
import os
import sys
import io
import multiprocessing
from pathlib import Path
from PIL import Image, ImageDraw
from torchvision.transforms import ToPILImage
from peft import PeftModel

# --- MEMORY/EMOJI FIX FOR WINDOWS ---
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add project folders to path
root_dir = Path(__file__).resolve().parent
for folder in root_dir.iterdir():
    if folder.is_dir() and folder.name[0].isdigit():
        sys.path.append(str(folder))

import config
from load_vllm import initialize_model_and_processor # type: ignore
from multimodal_prompt import generate_cot_prompt # type: ignore
from gradcam_visualization import generate_gradcam_heatmap, save_blended_heatmap # type: ignore

# --- THE TIMEOUT WRAPPER FUNCTION ---
def generate_heatmap_process(image_path, model_path, output_path):
    """Isolated function to run Grad-CAM so it can be timed out."""
    try:
        # Re-initialize only the parts needed for Grad-CAM in this sub-process
        model, processor = initialize_model_and_processor()
        model = PeftModel.from_pretrained(model, str(model_path), is_trainable=False).to(config.DEVICE)
        model.eval()
        
        raw_image = Image.open(image_path).convert("RGB").resize((512, 512))
        light_prompt = "<|user|>\n<image>\nLocate the brand logos and phishing indicators.\n<|assistant|>"
        light_inputs = processor(text=light_prompt, images=[raw_image], return_tensors="pt").to(config.DEVICE)
        
        with torch.autocast(device_type=config.DEVICE, dtype=torch.float16):
            heatmap = generate_gradcam_heatmap(model, light_inputs)
            
        save_blended_heatmap(raw_image, heatmap, str(output_path))
    except Exception as e:
        print(f"Error in heatmap process: {e}")

def run_live_scan(url: str, image_path: str, skip_heatmap: bool, disable_timeout: bool):
    print(f"🚀 Starting Live Scan...", flush=True)
    
    target_url = url.strip() if url.strip() else "[No URL Provided]"
    print(f"🔗 Target URL: {target_url}", flush=True)
    
    has_real_image = False
    if image_path and os.path.exists(image_path):
        raw_image = Image.open(image_path).convert("RGB").resize((512, 512))
        has_real_image = True
        print("📸 Real image detected and strictly optimized for VRAM.", flush=True)
    else:
        raw_image = Image.new('RGB', (512, 512), color=(255, 255, 255))
        print("⚠️ No image provided. Generating blank dummy image.", flush=True)

    output_dir = root_dir / "1.11 outputs" / "live_demo"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "live_report.json"
    heatmap_path = output_dir / "live_heatmap.png"
    
    if report_path.exists(): report_path.unlink()
    if heatmap_path.exists(): heatmap_path.unlink()

    print("🧠 Loading MultiModal VLLM...", flush=True)
    lora_path = root_dir / "1.4 models" / "MultiModal_SmolVLM_LoRA"
    model, processor = initialize_model_and_processor()
    model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False).to(config.DEVICE)
    model.eval()

    print("📝 Analyzing Visuals and URL...", flush=True)
    prompt = generate_cot_prompt(target_url, "") 
    if "<|assistant|>" in prompt:
        prompt = prompt.replace("<|assistant|>", "<|assistant|>\n1. BRAND IDENTIFIED:")
        
    inputs = processor(text=prompt, images=[raw_image], return_tensors="pt").to(config.DEVICE)
    
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=128, temperature=0.1, repetition_penalty=1.15, do_sample=True
        )
    
    new_tokens = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    full_text = "1. BRAND IDENTIFIED: " + new_tokens

    if "<|assistant|>" in full_text:
        full_text = full_text.split("<|assistant|>")[0].strip()
    elif "4." in full_text: 
        full_text = full_text.split("4.")[0].strip()

    brand, intent, mismatch = "Unknown", "Unknown", "Unknown"
    for line in full_text.split('\n'):
        if line.startswith("1. BRAND IDENTIFIED:") and brand == "Unknown": 
            brand = line.split(":", 1)[1].strip()
        elif line.startswith("2. ATTACK INTENT:") and intent == "Unknown": 
            intent = line.split(":", 1)[1].strip()
        elif line.startswith("3. URL MISMATCH:") and mismatch == "Unknown": 
            mismatch = line.split(":", 1)[1].strip()

    is_phishing = True if "Yes" in mismatch or "yes" in mismatch else False

    # Default timeout status
    heatmap_timeout = False

    # 5. Generate Grad-CAM Heatmap (WITH OPTIONAL TIMEOUT)
    if not skip_heatmap and has_real_image:
        if disable_timeout:
            print("🎨 Generating Interpretability Heatmap (Timeout DISABLED - Waiting indefinitely)...", flush=True)
        else:
            print("🎨 Generating Interpretability Heatmap (Safety Timeout: 90s)...", flush=True)
        
        # Save a temporary high-res version for the sub-process to read
        temp_raw_path = str(output_dir / "temp_raw_image.png")
        raw_image.save(temp_raw_path)
        
        # Nuclear memory flush before spawning new process
        del model, processor, out, inputs, prompt
        torch.cuda.empty_cache()
        gc.collect()

        # Spawn the heatmap generation in a separate process
        p = multiprocessing.Process(target=generate_heatmap_process, args=(temp_raw_path, lora_path, heatmap_path))
        p.start()
        
        # 🔥 THE NEW TIMEOUT LOGIC 🔥
        if disable_timeout:
            p.join()  # Waits forever
        else:
            p.join(90) # Waits for a maximum of 90 seconds
        
        if p.is_alive():
            print("⚠️ Heatmap generation timed out! Terminating process to protect system resources.", flush=True)
            p.terminate()
            p.join()
            heatmap_timeout = True
            
            # Create a placeholder image explaining the timeout
            placeholder = Image.new('RGB', (512, 512), color=(100, 30, 30))
            d = ImageDraw.Draw(placeholder)
            d.text((100, 250), "HARDWARE TIMEOUT: GRAD-CAM ABORTED", fill=(255, 255, 255))
            placeholder.save(str(heatmap_path))
            
        # Clean up temp image
        if os.path.exists(temp_raw_path):
            os.remove(temp_raw_path)

    elif not has_real_image:
        print("⏭️ No image provided. Skipping heatmap generation.", flush=True)
        placeholder = Image.new('RGB', (512, 512), color=(50, 50, 50))
        d = ImageDraw.Draw(placeholder)
        d.text((150, 250), "NO IMAGE PROVIDED", fill=(255, 255, 255))
        placeholder.save(str(heatmap_path))
    else:
        print("⏭️ Skip Heatmap requested. Bypassing backward-pass gradient processing.", flush=True)

    # Save Text Report
    report_data = {
        "url": target_url, 
        "brand": brand, 
        "intent": intent, 
        "mismatch": mismatch, 
        "raw_output": full_text, 
        "has_image": has_real_image,
        "is_phishing": is_phishing,
        "heatmap_timeout": heatmap_timeout
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)

    print("✅ Live Scan Complete!", flush=True)

if __name__ == "__main__":
    # Required for Windows multiprocessing safety
    multiprocessing.freeze_support()
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default="")
    parser.add_argument("--image", type=str, default="")
    parser.add_argument("--skip_heatmap", action="store_true", help="Bypass the Grad-CAM visualization phase.")
    
    # 🔥 NEW FLAG: Disable the 90-second timeout
    parser.add_argument("--disable_timeout", action="store_true", help="Allow Grad-CAM to run indefinitely without timing out.")
    args = parser.parse_args()
    
    config.init_project_structure()
    
    # Pass the new flag to the main function
    run_live_scan(args.url, args.image, args.skip_heatmap, args.disable_timeout)