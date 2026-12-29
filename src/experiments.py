"""
Phase 4: Comparative Architectural & Regularization Experiments.
Compares:
1. Baseline ECG_CNN_V3 (3-Stage 1D CNN)
2. ResNet1D (1D Deep Residual Network with skip connections)
3. InceptionTime1D (Multi-Scale Temporal Convolutional Network)
4. ECG_CNN_V3 with Physiologically Constrained Data Augmentation

Maintains identical patient-split distributions, seed determinism, and evaluation protocol.
Performs model selection strictly on the validation set, then evaluates on held-out test set.
Generates comparative summary tables and charts.
"""

import os
import json
import time
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from .train_centralized import CentralizedTrainer

def run_model_comparison(
    dataset_dir="dataset",
    output_base_dir="results/model_comparison",
    epochs=12,
    batch_size=64,
    seed=42
):
    output_base = Path(output_base_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    experiments = [
        {
            "name": "ECG_CNN_V3",
            "model_name": "ECG_CNN_V3",
            "augment_train": False,
            "description": "Baseline 3-Stage 1D CNN with Adaptive Pooling"
        },
        {
            "name": "ResNet1D",
            "model_name": "ResNet1D",
            "augment_train": False,
            "description": "1D Residual Network with skip connections"
        },
        {
            "name": "InceptionTime1D",
            "model_name": "InceptionTime1D",
            "augment_train": False,
            "description": "Multi-scale temporal inception kernels (9, 19, 39)"
        },
        {
            "name": "ECG_CNN_V3_Augmented",
            "model_name": "ECG_CNN_V3",
            "augment_train": True,
            "description": "Baseline CNN + Physiological baseline wander & sensor noise"
        }
    ]

    all_results = []
    print("=" * 70)
    print("      STARTING PHASE 4: ARCHITECTURAL COMPARISON EXPERIMENTS")
    print("=" * 70)

    for exp in experiments:
        exp_dir = output_base / exp["name"]
        print(f"\n>>> Running Experiment: {exp['name']} ({exp['description']})")

        trainer = CentralizedTrainer(
            model_name=exp["model_name"],
            dataset_dir=dataset_dir,
            output_dir=exp_dir,
            epochs=epochs,
            batch_size=batch_size,
            augment_train=exp["augment_train"],
            seed=seed
        )

        test_metrics, history = trainer.run()

        # Extract best validation macro F1 from history
        best_val_f1 = max(history["val_macro_f1"]) if history["val_macro_f1"] else 0.0
        best_val_acc = max(history["val_acc"]) if history["val_acc"] else 0.0

        record = {
            "Experiment": exp["name"],
            "Model Architecture": exp["model_name"],
            "Augmentation": "Yes" if exp["augment_train"] else "No",
            "Validation Acc (%)": round(best_val_acc, 2),
            "Validation Macro-F1 (%)": round(best_val_f1, 2),
            "Test Acc (%)": round(test_metrics["accuracy"] * 100.0, 2),
            "Test Macro-F1 (%)": round(test_metrics["macro_f1"] * 100.0, 2),
            "Test Weighted-F1 (%)": round(test_metrics["weighted_f1"] * 100.0, 2),
            "Test Macro ROC-AUC": round(test_metrics["roc_auc_macro"], 4) if test_metrics["roc_auc_macro"] else "N/A",
            "Training Time (s)": round(test_metrics["training_time_seconds"], 1)
        }
        all_results.append(record)

    # Save comparison dataframe
    df = pd.DataFrame(all_results)
    table_path = output_base / "model_comparison_table.csv"
    df.to_csv(table_path, index=False)

    json_path = output_base / "model_comparison_table.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4)

    # Print summary table
    print("\n" + "=" * 80)
    print("                 PHASE 4: EXPERIMENTAL COMPARISON TABLE")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)
    print(f"Saved comparison table to: {table_path}")

    # Plot comparative bar chart
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(df))
    width = 0.35

    ax.bar([i - width/2 for i in x], df["Validation Macro-F1 (%)"], width=width, label="Val Macro-F1 (%)", color="#1976d2")
    ax.bar([i + width/2 for i in x], df["Test Macro-F1 (%)"], width=width, label="Test Macro-F1 (%)", color="#388e3c")

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["Experiment"], rotation=15, ha="right")
    ax.set_ylabel("Macro F1-Score (%)")
    ax.set_title("Architecture & Augmentation Comparison on 12-Lead ECG Classification")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()

    chart_path = output_base / "architecture_comparison_chart.png"
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparative chart to: {chart_path}")

    return df

if __name__ == "__main__":
    run_model_comparison(epochs=12, batch_size=64, seed=42)
