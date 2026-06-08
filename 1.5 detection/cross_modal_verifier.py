"""
cross_modal_verifier.py
Deterministic logic for brand-domain mismatch detection.
"""
import tldextract
import Levenshtein
import logging

def calculate_domain_similarity(vllm_inferred_brand: str, actual_url: str) -> float:
    if not vllm_inferred_brand or vllm_inferred_brand.lower() in ["none", "unknown"]:
        return 0.5

    # Normalize: Remove common TLDs from the VLLM's string 
    brand = vllm_inferred_brand.lower().strip()
    for suffix in ['.com', '.net', '.org', '.gov', '.edu', '.my']:
        brand = brand.replace(suffix, '')
    brand = brand.strip()

    extracted = tldextract.extract(actual_url)
    domain_label = extracted.domain.lower()

    # Fuzzy logic: Check for containment or exact match 
    if domain_label == brand or brand in domain_label or domain_label in brand:
        return 0.0 if domain_label == brand else 0.2

    dist = Levenshtein.distance(brand, domain_label)
    max_len = max(len(brand), len(domain_label))
    violation = min(dist / max_len, 1.0) if max_len > 0 else 1.0

    if violation > 0.4:
        logging.warning(f"⚠️ Brand Mismatch: Detected '{brand}' on domain '{domain_label}' ")
        return 0.9
    return float(violation)