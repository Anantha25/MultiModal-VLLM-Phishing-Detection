"""
metrics.py

Provides evaluation metrics and visualization tools for the MultiModal project.
Calculates Accuracy, Precision, Recall, F1-Score, and False Positive Rate (FPR).
Includes automatic CSV report generation and ROC Curve optimization.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)
from typing import Dict, List

def calculate_metrics(y_true: List[int], y_pred: List[int], save_csv_path: str = None) -> Dict[str, float]:
    """
    Calculates standard classification metrics including FPR.
    Optionally saves the results to a CSV for easy thesis table creation.
    """
    # 1. Core Metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # 2. FPR Calculation: FPR = FP / (FP + TN)
    # labels=[0, 1] ensures the matrix is always 2x2 even if a class is missing
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    metrics = {
        "Accuracy": round(float(accuracy), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "F1-Score": round(float(f1), 4),
        "FPR": round(float(fpr), 4),
        "True_Positives": tp,
        "False_Positives": fp,
        "True_Negatives": tn,
        "False_Negatives": fn
    }

    # 3. Export to CSV (Thesis Ready)
    if save_csv_path:
        os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
        # We wrap in a list to make it a single-row DataFrame
        df = pd.DataFrame([metrics])
        df.to_csv(save_csv_path, index=False)
        print(f"📊 CSV Performance Report saved to: {save_csv_path}")

    return metrics

def save_confusion_matrix(y_true: List[int], y_pred: List[int], output_path: str) -> None:
    """
    Generates and saves a high-resolution heatmap of the confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    plt.figure(figsize=(8, 6))
    # Use 'Blues' for a professional look, annot=True to show the numbers
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Legitimate', 'Phishing'],
                yticklabels=['Legitimate', 'Phishing'],
                annot_kws={"size": 14, "weight": "bold"})
    
    plt.title('MultiModal: Confusion Matrix Analysis', fontsize=14, pad=20, fontweight='bold')
    plt.ylabel('Ground Truth (Actual)', fontsize=12)
    plt.xlabel('Model Prediction', fontsize=12)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"🖼️ Confusion matrix image saved to: {output_path}")

def plot_roc_curve_and_find_threshold(y_true: List[int], y_scores: List[float], output_path: str) -> float:
    """
    Plots the ROC curve and calculates the mathematically optimal threshold.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    # Calculate optimal threshold using Youden's J statistic (TPR - FPR)
    # This finds the exact spot that maximizes Recall while minimizing False Positives
    J = tpr - fpr
    ix = np.argmax(J)
    best_thresh = thresholds[ix]

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    
    # Highlight the optimal point on the graph
    plt.scatter(fpr[ix], tpr[ix], marker='o', color='red', zorder=5, 
                label=f'Optimal Threshold = {best_thresh:.3f}')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate (Recall)', fontsize=12)
    plt.title('MultiModal: ROC Curve & Threshold Optimization', fontsize=14, pad=20, fontweight='bold')
    plt.legend(loc="lower right")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"📈 ROC Curve saved to: {output_path}")
    print(f"🎯 Mathematically Optimal Threshold discovered: {best_thresh:.4f}")
    
    return best_thresh

# --- Test Block ---
if __name__ == "__main__":
    # Test Data: 4 Benign, 4 Phish
    true_labels = [0, 0, 0, 0, 1, 1, 1, 1]
    pred_labels = [0, 1, 0, 0, 1, 1, 0, 1] # 1 FP, 1 FN
    pred_scores = [0.1, 0.6, 0.2, 0.3, 0.8, 0.9, 0.4, 0.85] # Raw decimals for ROC
    
    # Target our output folder
    test_csv = "1.11 outputs/predictions/test_metrics.csv"
    test_img = "1.11 outputs/predictions/test_cm.png"
    test_roc = "1.11 outputs/predictions/test_roc.png"
    
    m = calculate_metrics(true_labels, pred_labels, save_csv_path=test_csv)
    save_confusion_matrix(true_labels, pred_labels, test_img)
    best_t = plot_roc_curve_and_find_threshold(true_labels, pred_scores, test_roc)
    
    print("\n📈 QUICK PERFORMANCE SUMMARY:")
    print(f"   Accuracy: {m['Accuracy']*100}% | F1: {m['F1-Score']}")
    print(f"   Optimal Threshold for next run: {best_t:.3f}")