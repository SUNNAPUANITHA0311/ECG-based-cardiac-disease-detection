"""
Comprehensive Model Evaluation Script for ECG Cardiac Disease Classification
Evaluates the existing federated checkpoint on the held-out test dataset (X_test.npy, y_test.npy)
and generates verified metrics, reports, and confusion matrix visualizations.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# 1. Define Model Architecture (identical to predict.py)
class ECG_CNN_V3(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)

def run_evaluation(project_dir=None):
    if project_dir is None:
        project_dir = os.path.dirname(os.path.abspath(__file__))

    models_dir = os.path.join(project_dir, "models")
    results_dir = os.path.join(project_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "ecg_federated_weighted_best.pth")
    x_test_path = os.path.join(project_dir, "X_test.npy")
    y_test_path = os.path.join(project_dir, "y_test.npy")

    class_names = ["CD", "HYP", "MI", "NORM", "STTC"]

    print("=" * 65)
    print("      ECG MODEL EVALUATION PIPELINE")
    print("=" * 65)
    print(f"Project Directory: {project_dir}")
    print(f"Model Checkpoint:  {model_path}")
    print(f"Test Signals (X):  {x_test_path}")
    print(f"Test Labels  (y):  {y_test_path}")

    # Check existence
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")
    if not os.path.exists(x_test_path) or not os.path.exists(y_test_path):
        raise FileNotFoundError(f"Test dataset files missing in: {project_dir}")

    # Load dataset
    print("\n[1/5] Loading test dataset...")
    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)

    print(f"  X_test shape: {X_test.shape} (dtype: {X_test.dtype})")
    print(f"  y_test shape: {y_test.shape} (dtype: {y_test.dtype})")
    print(f"  Signal range: min={X_test.min():.4f}, max={X_test.max():.4f}, mean={X_test.mean():.4f}, std={X_test.std():.4f}")

    # Class distribution
    unique, counts = np.unique(y_test, return_counts=True)
    dist_dict = {class_names[u]: int(c) for u, c in zip(unique, counts)}
    print(f"  Class Distribution: {dist_dict}")

    # Load model
    print("\n[2/5] Initializing architecture & loading checkpoint...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Evaluation Device: {device}")

    model = ECG_CNN_V3(num_classes=5)
    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    print("  Model weights successfully loaded into ECG_CNN_V3.")

    # Run inference in batches
    print("\n[3/5] Running inference across all test samples...")
    batch_size = 64
    num_samples = X_test.shape[0]
    all_preds = []
    all_probs = []

    # Expected shape: (N, 1000, 12) -> transposed to (N, 12, 1000) for Conv1D
    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_x = X_test[start_idx:end_idx] # (B, 1000, 12)
            
            # Rearrange (B, 1000, 12) -> (B, 12, 1000)
            tensor_x = torch.tensor(batch_x, dtype=torch.float32).permute(0, 2, 1).to(device)
            outputs = model(tensor_x)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_preds.extend(preds)
            all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    # Compute metrics
    print("\n[4/5] Calculating evaluation metrics...")
    acc = accuracy_score(y_test, all_preds)
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_test, all_preds, average='macro', zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_test, all_preds, average='weighted', zero_division=0
    )

    per_class_prec, per_class_rec, per_class_f1, per_class_sup = precision_recall_fscore_support(
        y_test, all_preds, average=None, zero_division=0
    )

    cm = confusion_matrix(y_test, all_preds)

    per_class_results = []
    for i, c_name in enumerate(class_names):
        per_class_results.append({
            "class": c_name,
            "precision": float(per_class_prec[i]),
            "recall": float(per_class_rec[i]),
            "f1_score": float(per_class_f1[i]),
            "support": int(per_class_sup[i])
        })

    metrics = {
        "model_checkpoint": os.path.basename(model_path),
        "total_test_samples": int(num_samples),
        "accuracy": float(acc),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_prec),
        "weighted_recall": float(weighted_rec),
        "weighted_f1": float(weighted_f1),
        "class_distribution": dist_dict,
        "per_class_metrics": per_class_results,
        "confusion_matrix": cm.tolist()
    }

    # Print summary
    print("\n" + "=" * 55)
    print("           VERIFIED MODEL EVALUATION RESULTS")
    print("=" * 55)
    print(f"Overall Test Accuracy:    {acc * 100:.2f}%")
    print(f"Macro Precision:          {macro_prec * 100:.2f}%")
    print(f"Macro Recall:             {macro_rec * 100:.2f}%")
    print(f"Macro F1-Score:           {macro_f1 * 100:.2f}%")
    print(f"Weighted F1-Score:        {weighted_f1 * 100:.2f}%")
    print("-" * 55)
    print("Per-Class Performance:")
    for res in per_class_results:
        print(f"  {res['class']:<5} | Precision: {res['precision']*100:6.2f}% | Recall: {res['recall']*100:6.2f}% | F1: {res['f1_score']*100:6.2f}% | Support: {res['support']}")
    print("-" * 55)
    print("Confusion Matrix (Rows: Actual, Cols: Predicted):")
    print("      " + "  ".join([f"{c:>5}" for c in class_names]))
    for i, row in enumerate(cm):
        print(f"{class_names[i]:<5} " + "  ".join([f"{val:>5}" for val in row]))
    print("=" * 55)

    # [5/5] Save Results
    print("\n[5/5] Saving evaluation artifacts to results/...")

    # 1. metrics.json
    metrics_path = os.path.join(results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"  Saved: {metrics_path}")

    # 2. classification_report.csv
    report_df = pd.DataFrame(per_class_results)
    report_csv_path = os.path.join(results_dir, "classification_report.csv")
    report_df.to_csv(report_csv_path, index=False)
    print(f"  Saved: {report_csv_path}")

    # 3. evaluation_report.txt
    report_txt_path = os.path.join(results_dir, "evaluation_report.txt")
    with open(report_txt_path, "w") as f:
        f.write("ECG CARDIAC DISEASE CLASSIFICATION - VERIFIED EVALUATION REPORT\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Evaluated Checkpoint: {model_path}\n")
        f.write(f"Test Signals (X_test): {x_test_path} (Shape: {X_test.shape})\n")
        f.write(f"Test Labels  (y_test): {y_test_path} (Shape: {y_test.shape})\n")
        f.write(f"Total Test Samples:   {num_samples}\n\n")
        f.write("OVERALL METRICS:\n")
        f.write(f"- Test Accuracy:      {acc * 100:.2f}%\n")
        f.write(f"- Macro Precision:    {macro_prec * 100:.2f}%\n")
        f.write(f"- Macro Recall:       {macro_rec * 100:.2f}%\n")
        f.write(f"- Macro F1-Score:     {macro_f1 * 100:.2f}%\n")
        f.write(f"- Weighted Precision: {weighted_prec * 100:.2f}%\n")
        f.write(f"- Weighted Recall:    {weighted_rec * 100:.2f}%\n")
        f.write(f"- Weighted F1-Score:  {weighted_f1 * 100:.2f}%\n\n")
        f.write("CLASS DISTRIBUTION IN TEST DATA:\n")
        for c, count in dist_dict.items():
            pct = (count / num_samples) * 100
            f.write(f"- {c:<5}: {count:5d} samples ({pct:5.2f}%)\n")
        f.write("\nPER-CLASS DETAILED PERFORMANCE:\n")
        f.write(classification_report(y_test, all_preds, target_names=class_names, digits=4, zero_division=0))
        f.write("\nCONFUSION MATRIX:\n")
        f.write("      " + "  ".join([f"{c:>6}" for c in class_names]) + "\n")
        for i, row in enumerate(cm):
            f.write(f"{class_names[i]:<6}" + "  ".join([f"{val:>6}" for val in row]) + "\n")
    print(f"  Saved: {report_txt_path}")

    # 4. confusion_matrix.png (if matplotlib is available)
    if HAS_MATPLOTLIB:
        cm_png_path = os.path.join(results_dir, "confusion_matrix.png")
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               xticklabels=class_names, yticklabels=class_names,
               title='Confusion Matrix - ECG Classification',
               ylabel='True Class',
               xlabel='Predicted Class')

        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        fig.tight_layout()
        plt.savefig(cm_png_path, dpi=300)
        plt.close()
        print(f"  Saved: {cm_png_path}")
    else:
        print("  Notice: matplotlib not installed; skipping graphical PNG confusion matrix.")

    print("\nEvaluation completed successfully!")
    return metrics

if __name__ == "__main__":
    run_evaluation()
