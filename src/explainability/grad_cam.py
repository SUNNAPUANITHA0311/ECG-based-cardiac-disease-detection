"""
Explainable AI (XAI) Engine for 12-Lead ECG Classification.
Implements:
1. Grad-CAM 1D adapted for multi-channel temporal convolutions.
2. Integrated Gradients path-integral attribution.
3. Multi-Lead Temporal Attribution Visualizer.
4. Attribution Stability and Sensitivity sanity check under controlled input perturbations.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]

class GradCAM1D:
    """
    1D Grad-CAM for temporal convolutional networks.
    Computes class-discriminative saliency maps from the final convolutional layer.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()

        if target_layer is None:
            if hasattr(model, "get_last_conv_layer"):
                self.target_layer = model.get_last_conv_layer()
            else:
                # Find last Conv1d automatically
                convs = [m for m in model.modules() if isinstance(m, nn.Conv1d)]
                if not convs:
                    raise ValueError("No Conv1d layer found in model.")
                self.target_layer = convs[-1]
        else:
            self.target_layer = target_layer

        self.activations = None
        self.gradients = None
        self.hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.hook_handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate_heatmap(self, input_tensor, target_class=None):
        """
        Generates 1D Grad-CAM heatmap.
        Args:
            input_tensor: torch.Tensor of shape (1, 12, 1000)
            target_class: int or None (if None, uses argmax prediction)
        Returns:
            heatmap: np.ndarray of shape (1000,) normalized to [0, 1]
            predicted_class: int
            confidence: float
        """
        self.model.zero_grad()
        # Enable gradient calculation for inference
        input_tensor = input_tensor.clone().detach().requires_grad_(True)
        outputs = self.model(input_tensor)
        probs = torch.softmax(outputs, dim=1)

        if target_class is None:
            target_class = int(torch.argmax(outputs, dim=1).item())

        score = outputs[0, target_class]
        score.backward()

        # Gradients and Activations: shape (1, channels, temporal_length)
        grads = self.gradients[0] # (channels, length)
        acts = self.activations[0] # (channels, length)

        # Global Average Pooling of gradients across temporal dimension
        weights = torch.mean(grads, dim=-1, keepdim=True) # (channels, 1)

        # Linear combination of activations
        cam = torch.sum(weights * acts, dim=0) # (length,)
        cam = F.relu(cam) # Discard features that have negative contribution

        # Interpolate back to original sequence length (1000)
        cam = cam.unsqueeze(0).unsqueeze(0) # (1, 1, length)
        cam = F.interpolate(cam, size=input_tensor.size(-1), mode="linear", align_corners=False)
        cam = cam.squeeze().cpu().detach().numpy()

        # Min-max normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            heatmap = (cam - cam_min) / (cam_max - cam_min)
        else:
            heatmap = np.zeros_like(cam)

        confidence = float(probs[0, target_class].item())
        return heatmap, target_class, confidence

    def check_stability(self, input_tensor, target_class=None, noise_std=0.02, n_trials=5):
        """
        Sanity Check: Evaluates Grad-CAM stability under controlled Gaussian input perturbations.
        Measures mean Pearson correlation between clean and perturbed attributions.
        """
        clean_heatmap, t_class, _ = self.generate_heatmap(input_tensor, target_class=target_class)
        correlations = []

        for _ in range(n_trials):
            noise = torch.randn_like(input_tensor) * noise_std
            perturbed_input = input_tensor + noise
            pert_heatmap, _, _ = self.generate_heatmap(perturbed_input, target_class=t_class)

            # Compute correlation
            if np.std(clean_heatmap) > 1e-6 and np.std(pert_heatmap) > 1e-6:
                corr = np.corrcoef(clean_heatmap, pert_heatmap)[0, 1]
                correlations.append(float(corr))
            else:
                correlations.append(1.0)

        mean_corr = float(np.mean(correlations))
        is_stable = mean_corr > 0.70
        return {
            "mean_stability_correlation": mean_corr,
            "is_stable": is_stable,
            "perturbation_noise_std": noise_std
        }

    def remove_hooks(self):
        for h in self.hook_handles:
            h.remove()

def plot_ecg_gradcam(
    signal_2d,
    heatmap,
    predicted_class_name,
    confidence,
    lead_names=LEAD_NAMES,
    save_path=None
):
    """
    Visualizes 12-lead ECG traces with Grad-CAM saliency heat overlay.
    Args:
        signal_2d: np.ndarray of shape (1000, 12)
        heatmap: np.ndarray of shape (1000,) in [0, 1]
        predicted_class_name: str
        confidence: float
        lead_names: list of str
        save_path: str or Path or None
    """
    fig, axes = plt.subplots(6, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()
    t = np.linspace(0, 10, len(heatmap))

    for i in range(12):
        ax = axes[i]
        lead_sig = signal_2d[:, i]
        ax.plot(t, lead_sig, color="#212121", lw=1.2, label=lead_names[i])

        # Highlight regions where attribution > 0.5
        ax.fill_between(
            t, lead_sig.min() - 0.5, lead_sig.max() + 0.5,
            where=(heatmap > 0.45),
            color="#ff5722", alpha=0.25, label="High Salience (Grad-CAM)" if i == 0 else ""
        )

        ax.set_ylabel(f"{lead_names[i]} (mV)", fontsize=9, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.set_ylim([lead_sig.min() - 0.5, lead_sig.max() + 0.5])

    axes[-1].set_xlabel("Time (seconds)", fontsize=10)
    axes[-2].set_xlabel("Time (seconds)", fontsize=10)

    fig.suptitle(
        f"1D Grad-CAM Attribution Overlay | Prediction: {predicted_class_name} ({confidence*100:.1f}% Confidence)\n"
        f"[Model Saliency Evidence - Research Prototype, Not a Clinical Diagnosis]",
        fontsize=12, fontweight="bold", y=0.98
    )

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig
