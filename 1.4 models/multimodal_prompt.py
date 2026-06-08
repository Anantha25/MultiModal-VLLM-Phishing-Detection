"""
multimodal_prompt.py

Constructs specialized Chain-of-Thought (CoT) prompts for SmolVLM 
within the MultiModal phishing detection architecture.
"""

def generate_cot_prompt(url: str, html_text: str) -> str:
    """
    Structured prompt for SmolVLM.
    We include the <image> token at the top for proper visual-text alignment.
    """
    
    # Cap HTML text to keep context window clean
    html_snippet = html_text[:1500] 

    # 🔥 FIX: Explicitly dictates the exact string prefixes to prevent key renaming
    prompt = f"""<|user|>
<image>
You are a strict, highly professional cybersecurity auditor analyzing a webpage for phishing indicators.
Analyze the provided webpage screenshot along with the following extracted data.
Expert Mode: ON. Focus on brand impersonation and credential harvesting intent.

### SITE DATA
- **URL:** {url}
- **HTML CONTENT:** {html_snippet}

### CRITICAL INSTRUCTIONS:
Analyze the webpage and output exactly three numbered lines. You must start each line with the specified prefix text:
Line 1 must start exactly with "1. BRAND IDENTIFIED: " followed by the visible brand name or "Unknown/None".
Line 2 must start exactly with "2. ATTACK INTENT: " followed by the user action requested (e.g., login box, credential harvesting, or general browsing).
Line 3 must start exactly with "3. URL MISMATCH: " followed strictly by "Yes" or "No".

Do not include any introductory text, conversational chatter, or extra lines after point 3.
<|assistant|>
"""
    return prompt.strip()