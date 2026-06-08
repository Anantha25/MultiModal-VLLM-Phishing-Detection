"""
gradcam_visualization.py

VRAM-Optimized MultiModal Grad-CAM for SmolVLM.
Highlights where the VLLM is 'looking' when identifying phishing indicators.
Uses hooks on the SigLIP vision tower inside 4-bit quantized SmolVLM.
"""

import os
import sys
import torch
import gc
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from torchvision.transforms import ToPILImage
from peft import PeftModel

# --- Auto-Pathing System ---
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "1.2 datasets"))
sys.path.append(str(root_dir / "1.4 models"))

import config
from phishing_dataset import PhishingDataset # type: ignore
from load_vllm import initialize_model_and_processor # type: ignore

# --- Environment Fix for RTX 3070 8GB ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def generate_gradcam_heatmap(model, inputs: dict) -> np.ndarray:
    """
    Generates a visual heatmap specifically for SmolVLM (Idefics3 architecture).
    Targets the final layer of the SigLIP vision encoder.
    """
    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output[0] if isinstance(output, tuple) else output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    # --- TARGET: SmolVLM (Idefics3) Vision Tower ---
    # In SmolVLM, the path is: model.model.vision_model.encoder.layers
    try:
        # Accessing the PeftModel's base model to find the vision tower
        vision_tower = model.base_model.model.model.vision_model
        target_layer = vision_tower.encoder.layers[-1]
    except AttributeError:
        # Fallback for different loading states
        target_layer = model.model.vision_model.encoder.layers[-1]
        
    print(f"🎯 Target Layer Identified: {target_layer.__class__.__name__}")

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    model.eval()
    
    # Forward Pass
    with torch.amp.autocast('cuda'):
        outputs = model(**inputs, output_hidden_states=True)
        # We target the mean of the hidden states to backpropagate visual importance
        target_score = outputs.hidden_states[-1].mean()

    model.zero_grad()
    target_score.backward()

    # Process Gradients and Activations
    grads = gradients[0].cpu().detach().numpy()
    acts = activations[0].cpu().detach().numpy()

    # SmolVLM uses a patch-based sequence. We must reshape it to a grid.
    # B, Seq, Dim -> B, Dim, H, W
    b, s, d = acts.shape
    side = int(np.sqrt(s)) 
    
    # Reshape flattened patches back into a 2D grid
    acts = acts.transpose(0, 2, 1).reshape(b, d, side, side)
    grads = grads.transpose(0, 2, 1).reshape(b, d, side, side)

    weights = np.mean(grads[0], axis=(1, 2))
    cam = np.zeros(acts.shape[2:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[0, i, :, :]

    cam = np.maximum(cam, 0)
    
    # Resize to original input size
    target_size = (inputs['pixel_values'].shape[-1], inputs['pixel_values'].shape[-2])
    cam = cv2.resize(cam, target_size)
    cam -= cam.min()
    cam /= (cam.max() + 1e-8)

    handle_f.remove()
    handle_b.remove()

    return cam

def save_blended_heatmap(original_image: Image, heatmap: np.ndarray, output_path: str):
    """Blends original screenshot (grayscale) with JET heatmap and saves."""
    # Convert PIL to BGR OpenCV image
    img = cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR)
    
    # Standardize image size for the heatmap overlay
    img = cv2.resize(img, (heatmap.shape[1], heatmap.shape[0]))
    
    # Convert heatmap to JET color space
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    
    # Blend: Image 60% weight, Heatmap 40% weight
    blended = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
    
    # Ensure output directory exists and save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, blended)

if __name__ == "__main__":
    print("🚀 Initializing Optimized MultiModal Grad-CAM for SmolVLM...")
    
    # Load 4-bit model and attach trained LoRA weights
    try:
        base_id = "HuggingFaceTB/SmolVLM-Instruct"
        lora_path = root_dir / "1.4 models" / "MultiModal_SmolVLM_LoRA"
        
        print(f"📦 Loading Fine-tuned VLLM from {lora_path}...")
        model, processor = initialize_model_and_processor(base_id, load_in_4bit=True)
        model = PeftModel.from_pretrained(model, str(lora_path))
        
        # Prepare test sample from your new processed folders
        config.init_project_structure()
        dataset = PhishingDataset(processed_dir=config.PROCESSED_DIR)
        
        if len(dataset) == 0:
            print("❌ Dataset is empty. Run 'prep' phase first.")
            sys.exit(1)
            
        sample = dataset[0] # Grab first available sample
        pil_img = ToPILImage()(sample['image'])
        
        # Process inputs using the MultiModal chat template
        from multimodal_prompt import generate_cot_prompt # type: ignore
        prompt_text = generate_cot_prompt(sample['url'], sample['html_text'])
        
        inputs = processor(text=prompt_text, images=[pil_img], return_tensors="pt").to(config.DEVICE)

        print(f"🔥 Generating MultiModal visual heatmap (JET) for {sample['sample_id']}...")
        
        with torch.amp.autocast('cuda'):
             heatmap = generate_gradcam_heatmap(model, inputs)
        
        # Save output to authorizations folder
        out_filename = f"heatmap_{sample['sample_id']}_{ground_truth}.png" # type: ignore
        out_path = str(root_dir / "1.11 outputs" / "visualizations" / out_filename)
        save_blended_heatmap(pil_img, heatmap, out_path)
        
        print(f"✅ Success! Heatmap saved to: {out_filename}")
        
    except torch.cuda.OutOfMemoryError:
        print("❌ Still OOM. Close all other applications (Chrome, Teams, etc.) and try again.")
    except Exception as e:
        print(f"❌ Grad-CAM failed: {e}")
    finally:
        # Clear VRAM cache aggressively
        gc.collect()
        torch.cuda.empty_cache()