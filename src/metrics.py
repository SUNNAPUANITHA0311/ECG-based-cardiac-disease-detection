"""
Comprehensive Evaluation Metrics Module for ECG Classification.
Computes:
- Overall Accuracy
- Macro Precision, Recall, F1-Score
- Weighted Precision, Recall, F1-Score
- Per-Class Precision, Recall, F1, and Support
- Confusion Matrix
- One-vs-Rest ROC-AUC and Precision-Recall AUC (Average Precision)
- Matplotlib visualizations for confusion matrices and ROC curves
"""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)
import matplotlib.pyplot as plt

CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]

def compute_all_metrics(y_true, y_pred, y_prob=None, class_names=CLASS_NAMES):
    """
    Computes all standard clinical diagnostic metrics.
    Args:
        y_true: 1D array of true integer labels
        y_pred: 1D array of predicted integer labels
        y_prob: 2D array of predicted class probabilities (N, num_classes)
        class_names: list of class name strings
    Returns:
        dict: comprehensive metrics dictionary
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    num_classes = len(class_names)

    # 1. Overall Metrics
    acc = accuracy_score(y_true, y_pred)
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # 2. Per-Class Metrics
    per_prec, per_rec, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=range(num_classes), zero_division=0
    )

    per_class_list = []
    for i, c_name in enumerate(class_names):
        per_class_list.append({
            "class_index": i,
            "class_name": c_name,
            "precision": float(per_prec[i]),
            "recall": float(per_rec[i]),
            "f1_score": float(per_f1[i]),
            "support": int(per_sup[i])
        })

    # 3. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))

    # 4. ROC-AUC and PR-AUC (if probabilities provided)
    roc_auc_macro = None
    pr_auc_macro = None
    per_class_roc_auc = {}
    per_class_pr_auc = {}

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        # Binarize one-hot
        y_true_one_hot = np.eye(num_classes)[y_true]

        try:
            roc_auc_macro = float(roc_auc_score(y_true_one_hot, y_prob, average="macro", multi_class="ovr"))
            pr_auc_macro = float(average_precision_score(y_true_one_hot, y_prob, average="macro"))

            for i, c_name in enumerate(class_names):
                if len(np.unique(y_true_one_hot[:, i])) > 1:
                    per_class_roc_auc[c_name] = float(roc_auc_score(y_true_one_hot[:, i], y_prob[:, i]))
                    per_class_pr_auc[c_name] = float(average_precision_score(y_true_one_hot[:, i], y_prob[:, i]))
                else:
                    per_class_roc_auc[c_name] = 0.0
                    per_class_pr_auc[c_name] = 0.0
        except Exception as e:
            print(f"Warning: ROC/PR-AUC calculation exception: {e}")

    results = {
        "total_samples": int(len(y_true)),
        "accuracy": float(acc),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_prec),
        "weighted_recall": float(weighted_rec),
        "weighted_f1": float(weighted_f1),
        "roc_auc_macro": roc_auc_macro,
        "pr_auc_macro": pr_auc_macro,
        "per_class_metrics": per_class_list,
        "per_class_roc_auc": per_class_roc_auc,
        "per_class_pr_auc": per_class_pr_auc,
        "confusion_matrix": cm.tolist()
    }

    return results

def plot_confusion_matrix(cm, class_names=CLASS_NAMES, save_path=None, title="Confusion Matrix"):
    """Plots and saves an enhanced confusion matrix."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cm = np.asarray(cm)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Diagnosis",
        xlabel="Predicted Diagnosis"
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )
    fig.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig

def plot_roc_curves(y_true, y_prob, class_names=CLASS_NAMES, save_path=None):
    """Plots and saves multi-class One-vs-Rest ROC curves."""
    num_classes = len(class_names)
    y_true_one_hot = np.eye(num_classes)[y_true]

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#d32f2f", "#7b1fa2", "#e65100", "#2e7d32", "#0288d1"]

    for i, c_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_one_hot[:, i], y_prob[:, i])
        auc_val = roc_auc_score(y_true_one_hot[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2, label=f"{c_name} (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("One-vs-Rest ROC Curves - 12-Lead ECG Classification")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig
