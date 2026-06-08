"""
train_vllm.py

Executes the PEFT/LoRA fine-tuning loop for the MultiModal VLLM.
Optimized for 8GB VRAM using 4-bit quantization and paged optimizers.
"""

import os
import sys
import torch
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# HuggingFace & PEFT libraries
from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

# --- Map Custom Project Folders ---
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "1.2 datasets"))
sys.path.append(str(root_dir / "1.4 models"))
sys.path.append(str(root_dir / "1.5 detection"))

import config
from phishing_dataset import PhishingDataset # type: ignore
from load_vllm import initialize_model_and_processor, setup_lora # type: ignore
from multimodal_prompt import generate_cot_prompt # type: ignore

# --- Configuration ---
OUTPUT_DIR = str(root_dir / "1.11 outputs" / "vllm_checkpoints")
MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"

def format_dataset_for_vllm(dataset, processor):
    """
    Transforms MultiModal PhishingDataset into the Conversation format 
    required by the HuggingFace SFTTrainer.
    """
    formatted_data = []
    
    print(f"🔄 Formatting {len(dataset)} samples for MultiModal training...")
    
    for i in tqdm(range(len(dataset)), desc="Preparing Conversations"):
        sample = dataset[i]
        
        # 1. Generate the prompt using the MultiModal logic
        prompt_text = generate_cot_prompt(sample['url'], sample['html_text'])
        
        # 2. Define the Target JSON (Ground Truth)
        is_phish = "true" if sample['label'].item() == 1 else "false"
        target_json = f"""{{
  "is_phishing": {is_phish},
  "brand": "{sample['category']}",
  "intent": "analysis",
  "confidence": 0.95
}}"""

        # 3. Create the chat structure
        # We remove the separate {"type": "image"} here because 
        # generate_cot_prompt already includes the <image> token.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": target_json}
                ]
            }
        ]
        
        # Apply the chat template (SmolVLM specific)
        # Note: 'images' will be passed separately by the trainer
        text_prompt = processor.apply_chat_template(messages, tokenize=False)
        
        # Convert tensor back to PIL for the trainer's image processor
        from torchvision.transforms import ToPILImage
        pil_image = ToPILImage()(sample['image'])
        
        formatted_data.append({
            "text": text_prompt, 
            "images": [pil_image]
        })
        
        return Dataset.from_list(formatted_data)


def run_lora_finetuning():
    """Main fine-tuning execution block."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n🚀 STEP 1: Loading Quantized MultiModal Model...")
    model, processor = initialize_model_and_processor(MODEL_ID, load_in_4bit=True)
    
    print("\n🚀 STEP 2: Setting up LoRA Adapters...")
    model = setup_lora(model)
    
    # Crucial for 8GB VRAM: Enable gradient checkpointing
    model.gradient_checkpointing_enable()

    print("\n🚀 STEP 3: Preparing Data...")
    # This automatically pulls from 1.1 data/processed/
    raw_dataset = PhishingDataset(processed_dir=config.PROCESSED_DIR) 
    hf_dataset = format_dataset_for_vllm(raw_dataset, processor)

    print("\n🚀 STEP 4: Configuring Training Arguments (VRAM Optimized)...")
    # SFTConfig replaces TrainingArguments in latest TRL
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        max_length=4096, 
        per_device_train_batch_size=1, 
        gradient_accumulation_steps=16, 
        learning_rate=1e-4,
        num_train_epochs=2, # <-- SPEEDUP: Dropped to 2 epochs
        logging_steps=1,
        save_strategy="epoch",
        optim="paged_adamw_8bit", 
        bf16=True if torch.cuda.is_bf16_supported() else False,
        fp16=not torch.cuda.is_bf16_supported(),
        remove_unused_columns=False, 
        report_to="none",
        dataloader_num_workers=4 # <-- SPEEDUP: CPU image pre-loading
    )

    print("\n🚀 STEP 5: Initializing MultiModal Trainer...")
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=hf_dataset,
        data_collator=None, 
    )

    print("\n🔥 STARTING MULTIMODAL FINE-TUNING (RESUMING) 🔥")
    # <-- RESUME COMMAND: Automatically finds the latest checkpoint folder
    trainer.train(resume_from_checkpoint=True)

    print("\n🚀 STEP 6: Saving MultiModal LoRA Weights...")
    final_save_path = str(root_dir / "1.4 models" / "MultiModal_SmolVLM_LoRA")
    trainer.model.save_pretrained(final_save_path)
    processor.save_pretrained(final_save_path)
    print(f"✅ Success! Trained weights saved to: {final_save_path}")

if __name__ == "__main__":
    try:
        run_lora_finetuning()
    except Exception as e:
        print(f"\n❌ Fine-tuning failed: {e}")