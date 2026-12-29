"""Compatibility wrapper for the existing Grad-CAM implementation."""

import torch
from src.explainability.grad_cam import GradCAM1D


def generate_gradcam(model, input_tensor, target_class=None):
    """Generate a Grad-CAM heatmap for an ECG input tensor."""
    gradcam = GradCAM1D(model)

    try:
        heatmap, _, _ = gradcam.generate_heatmap(
            input_tensor, target_class=target_class
        )
        return torch.as_tensor(
            heatmap,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        ).reshape(1, 1, -1, 1)
    finally:
        gradcam.remove_hooks()