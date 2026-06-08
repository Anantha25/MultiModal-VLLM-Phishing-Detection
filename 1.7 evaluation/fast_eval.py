import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve

# 1. Load data and the Meta-Model
df = pd.read_csv("1.11 outputs/predictions/ensemble_training_data.csv")
X = df[['p_vllm', 's_det', 'p_rf']]
y_true = df["Ground Truth"].values

meta_model = joblib.load("1.4 models/meta_model.joblib")

# 2. Get the new AI-weighted probabilities
y_scores = meta_model.predict_proba(X)[:, 1]

# 3. Find the exact perfect threshold for the new AI
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
ix = np.argmax(tpr - fpr)
best_tau = thresholds[ix]

# 4. Generate final predictions
y_pred = (y_scores >= best_tau).astype(int)

# 5. Calculate final metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
final_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

print("="*50)
print(f"🏆 FINAL ENSEMBLE THESIS RESULTS")
print("="*50)
print(f"Optimal Ensemble Threshold: {best_tau:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"FPR:       {final_fpr:.4f}")
print("-" * 50)
print(f"True Positives  (Caught): {tp}")
print(f"False Positives (Alarms): {fp}")
print("="*50)