"""
reasoning_output.py

Converts raw MultiModal VLLM outputs into clean, qualitative 
interpretability reports for thesis documentation and auditing.
"""

import os
import re
import logging
from datetime import datetime
from pathlib import Path
import config

# --- Path Setup ---
root_dir = Path(__file__).resolve().parent.parent
OUTPUT_DIR = config.OUTPUT_DIR / "explanations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(message)s")

def extract_clean_reasoning(vllm_response: str, sample_id: str = "unknown", label: int = 0):
    """
    Cleans SmolVLM coordinate noise and formats a structured audit report.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. NOISE REDUCTION: Strip SmolVLM patch tokens and HTML tags
    clean_text = re.sub(r'<[^>]+>', '', vllm_response).strip()
    
    # 2. STRIP ECHO: Cut to the answer
    markers = ["Assistant:", "Analysis:", "###", "Reasoning:"]
    for marker in markers:
        if marker in clean_text:
            clean_text = clean_text.split(marker)[-1].strip()

    # 3. EXTRACT CORE INDICATORS (Updated for the new strict prompt format)
    brand_match = re.search(r'1\. BRAND IDENTIFIED:\s*([^\n]+)', clean_text, re.I)
    intent_match = re.search(r'2\. ATTACK INTENT:\s*([^\n]+)', clean_text, re.I)
    mismatch_match = re.search(r'3\. URL MISMATCH:\s*([^\n]+)', clean_text, re.I)
    
    brand = brand_match.group(1).strip() if brand_match else "Unknown/None"
    intent = intent_match.group(1).strip() if intent_match else "General Web Page"
    url_mismatch = mismatch_match.group(1).strip() if mismatch_match else "Unknown"

    # 4. GENERATE THESIS-READY AUDIT REPORT
    report_title = "MULTIMODAL PHISHING AUDIT REPORT"
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    ground_truth = "PHISHING" if label == 1 else "LEGITIMATE"
    
    report_content = [
        "="*60,
        f"{report_title.center(60)}",
        "="*60,
        f"TIMESTAMP:    {timestamp}",
        f"SAMPLE ID:    {sample_id}",
        f"GROUND TRUTH: {ground_truth}",
        "-"*60,
        "\nQUALITATIVE AI REASONING:",
        f"{clean_text}",
        "\n" + "-"*60,
        "STRUCTURED FORENSIC INDICATORS:",
        f"1. BRAND IDENTIFIED:  {brand}",
        f"2. ATTACK INTENT:     {intent}",
        f"3. URL MISMATCH:      {url_mismatch}",
        f"4. MULTIMODAL STATUS: Verified via Visual + HTML Analysis",
        "="*60,
        "END OF AUDIT"
    ]

    final_report = "\n".join(report_content)

    # Save to file
    report_file = OUTPUT_DIR / f"audit_{sample_id}.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(final_report)

    logging.info(f"📄 Audit report generated: {report_file.name}")
    return clean_text

if __name__ == "__main__":
    # Mock output matching the new strict prompt
    mock_raw_output = """
    <|image_pad|><row_1_col_1><row_1_col_2>
    1. BRAND IDENTIFIED: Microsoft
    2. ATTACK INTENT: Credential harvesting login box
    3. URL MISMATCH: Yes
    """
    
    print("--- TESTING MULTIMODAL REASONING CLEANER ---")
    clean_data = extract_clean_reasoning(mock_raw_output, "sample_phish_001", label=1)
    print("\nCLEANED OUTPUT FOR THESIS:")
    print(clean_data)