"""
load_vllm.py

Handles:
1. Loading pretrained Vision-Language Models (VLLMs) for the MultiModal project.
2. 4-bit Quantization (NF4) for RTX 3070 VRAM efficiency.
3. LoRA configuration optimized for SmolVLM architecture.
"""

import torch
import sys
from pathlib import Path
from typing import Tuple, Any

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

def initialize_model_and_processor(
    model_name: str = "HuggingFaceTB/SmolVLM-Instruct",
    load_in_4bit: bool = True
) -> Tuple[Any, Any]:
    """
    Load SmolVLM with 4-bit quantization and prepare for kbit training.
    """
    print(f"🚀 Initializing MultiModal VLLM: {model_name}...")

    # 1. 4-bit Quantization Config
    quant_config = None
    if load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16, # RTX 3070 supports this
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

    # 2. Load Processor
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    # 3. Load Model
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto", # Automatically maps to your GPU
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    # 4. Prepare for Quantized Training
    model = prepare_model_for_kbit_training(model)
    
    print(f"✅ Model loaded into {model.device}")
    return model, processor

def setup_lora(model: torch.nn.Module) -> torch.nn.Module:
    """
    Apply LoRA to SmolVLM. 
    Targeting 'all-linear' ensures we train the vision-language projector.
    """
    print("🔧 Configuring MultiModal LoRA adapters...")
    
    lora_config = LoraConfig(
        r=16, # Increased rank slightly for better multimodal reasoning
        lora_alpha=32,
        # Targeting common SmolVLM layers. 'all-linear' is a safe bet for SmolVLM
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model

if __name__ == "__main__":
    # Test Block
    try:
        model, proc = initialize_model_and_processor()
        model = setup_lora(model)
        print("\n🎉 MultiModal VLLM successfully initialized for training!")
    except Exception as e:
        print(f"❌ Error during VLLM setup: {e}")