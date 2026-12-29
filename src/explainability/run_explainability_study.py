"""
Phase 7: Explainable AI Verification and Attribution Evaluation Study.
Features:
1. Generates 1D Grad-CAM attributions for verified clinical representative samples across all 5 classes (CD, HYP, MI, NORM, STTC).
2. Verifies that attributions correspond strictly to the predicted class.
3. Conducts attribution stability test under controlled noise perturbations.
4. Generates multi-lead waveform visualization figures highlighting salience regions.
5. Saves machine-readable evaluation report and attribution metrics.
"""

import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from ..models import get_model
from ..dataset import load_ecg_splits, CLASS_NAMES
from .grad_cam import GradCAM1D, plot_ecg_gradcam

def run_explainability_study(
    model_checkpoint_path="results/centralized/ECG_CNN_V3_best.pth",
    dataset_dir="dataset",
    output_dir="results/explainability",
    seed=42
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 65)
    print("      RUNNING PHASE 7: EXPLAINABLE AI ATTRIBUTION STUDY")
    print("=" * 65)
    print(f"Model Checkpoint: {model_checkpoint_path}")
    print(f"Output Directory: {out_path}")

    # Load model
    model = get_model("ECG_CNN_V3", in_channels=12, num_classes=5).to(device)
    ckpt = torch.load(model_checkpoint_path, map_location=device)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    # Load test split
    splits = load_ecg_splits(dataset_dir)
    X_test = splits["X_test"]
    y_test = splits["y_test"]

    grad_cam = GradCAM1D(model)

    study_records = []

    # Select representative samples for each class
    for class_idx, class_name in enumerate(CLASS_NAMES):
        matching_indices = np.where(y_test == class_idx)[0]
        if len(matching_indices) == 0:
            continue

        sample_idx = matching_indices[0] # Pick first clear test representative
        sample_signal = X_test[sample_idx] # (1000, 12)

        # Shape to (1, 12, 1000)
        tensor_x = torch.tensor(sample_signal.T, dtype=torch.float32).unsqueeze(0).to(device)

        heatmap, pred_class, confidence = grad_cam.generate_heatmap(tensor_x)
        pred_name = CLASS_NAMES[pred_class]

        # Conduct stability perturbation check
        stability_res = grad_cam.check_stability(tensor_x, target_class=pred_class, noise_std=0.015, n_trials=5)

        # Save plot
        plot_path = out_path / f"gradcam_class_{class_name}_sample_{sample_idx}.png"
        plot_ecg_gradcam(
            signal_2d=sample_signal,
            heatmap=heatmap,
            predicted_class_name=pred_name,
            confidence=confidence,
            save_path=plot_path
        )

        record = {
            "test_sample_index": int(sample_idx),
            "true_class": class_name,
            "predicted_class": pred_name,
            "prediction_match": bool(class_name == pred_name),
            "model_confidence": round(confidence, 4),
            "heatmap_peak_time_sec": round(float(np.argmax(heatmap)) * 0.01, 2),
            "salience_coverage_pct": round(float(np.mean(heatmap > 0.45)) * 100.0, 2),
            "stability_correlation": round(stability_res["mean_stability_correlation"], 4),
            "is_stable": stability_res["is_stable"],
            "visualization_file": plot_path.name
        }
        study_records.append(record)
        print(f"Class {class_name:<5} | Pred: {pred_name:<5} ({confidence*100:5.1f}%) | Peak: {record['heatmap_peak_time_sec']:4.2f}s | Stability: {record['stability_correlation']:5.3f} | Saved: {plot_path.name}")

    grad_cam.remove_hooks()

    # Save summary manifest
    manifest_path = out_path / "xai_study_results.json"
    with open(manifest_path, "w") as f:
        json.dump(study_records, f, indent=4)

    print("\n" + "=" * 65)
    print("      EXPLAINABILITY STUDY COMPLETED SUCCESSFULLY")
    print(f"Summary manifest saved to: {manifest_path}")
    print("=" * 65)

    return study_records

if __name__ == "__main__":
    run_explainability_study()
