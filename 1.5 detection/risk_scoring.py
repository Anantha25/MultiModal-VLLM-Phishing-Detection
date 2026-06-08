"""
risk_scoring.py

The Fusion Engine for the MultiModal pipeline.
Upgraded to use the trained Logistic Regression Meta-Learner (Stacking Ensemble).
"""

import joblib
import pandas as pd
from typing import Dict, Any
from pathlib import Path

# --- Load the trained Meta-Learner AI ---
root_dir = Path(__file__).resolve().parent.parent
meta_model_path = root_dir / "1.4 models" / "meta_model.joblib"

try:
    meta_model = joblib.load(meta_model_path)
    print("🟢 Meta-Learner loaded successfully for risk scoring.")
except Exception as e:
    meta_model = None
    print(f"🟡 Meta-Learner not found, falling back to legacy math. Error: {e}")

def aggregate_final_risk(
    p_vllm: float,
    s_deterministic: float,
    p_rf: float,
    is_brand_unknown: bool = False,
    weights: Dict[str, float] = None,
    tau: float = 0.4394
) -> Dict[str, Any]:
    """
    Dynamic Weighted Fusion of Multimodal Signals using Ensemble Learning.
    """

    # 1. Normalize inputs to ensure safe bounds
    p_vllm = max(0.0, min(p_vllm, 1.0))
    s_deterministic = max(0.0, min(s_deterministic, 1.0))
    p_rf = max(0.0, min(p_rf, 1.0))

    override_applied = False
    unknown_penalty_applied = is_brand_unknown

    if meta_model is not None:
        # ---------------------------------------------------------
        # THE ENSEMBLE PATH (New AI Logic)
        # ---------------------------------------------------------
        # The AI dynamically applies the calculated coefficients 
        features = pd.DataFrame([[p_vllm, s_deterministic, p_rf]], columns=['p_vllm', 's_det', 'p_rf'])
        
        # Extract the probability that the sample is class 1 (Phishing)
        final_score = float(meta_model.predict_proba(features)[0][1])
        
        # Extract learned weights for the log
        w1, w2, w3 = meta_model.coef_[0]
        
    else:
        # ---------------------------------------------------------
        # THE LEGACY FALLBACK PATH (If model file goes missing)
        # ---------------------------------------------------------
        w1, w2, w3 = 0.30, 0.35, 0.35
        base_score = (w1 * p_vllm) + (w2 * s_deterministic) + (w3 * p_rf)

        if is_brand_unknown:
            base_score += 0.08
            tau = 0.2105

        final_score = base_score

        # Legacy Overrides
        if s_deterministic > 0.80:
            final_score = max(final_score, 0.85)
            override_applied = True
        if is_brand_unknown and (p_rf > 0.50 or s_deterministic > 0.50):
            final_score = max(final_score, 0.70)
            override_applied = True
        if p_rf > 0.80:
            final_score = max(final_score, 0.75)
            override_applied = True

    # 2. Final Decision using the optimized threshold
    is_phishing = bool(final_score >= tau)

    return {
        "final_risk_score": round(final_score, 4),
        "verdict": "PHISHING" if is_phishing else "LEGITIMATE",
        "is_phishing": is_phishing,
        "override_triggered": override_applied,
        "unknown_penalty": unknown_penalty_applied,
        "contributions": {
            "vllm_raw": p_vllm,
            "deterministic_raw": s_deterministic,
            "rf_raw": p_rf
        },
        "weights": {
            "w_vllm": round(w1, 4),
            "w_det": round(w2, 4),
            "w_rf": round(w3, 4)
        }
    }

# --- Quick Local Test ---
if __name__ == "__main__":
    res = aggregate_final_risk(0.9, 0.0, 0.85)
    print(f"Test Result: {res}")