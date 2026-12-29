import torch
import numpy as np
import pytest
from ecg_federated.models import get_model
from ecg_federated.dataset import CLASS_NAMES

def test_model_forward_shape():
    # Create a dummy input tensor (batch, channels, length)
    batch = 2
    channels = 12
    length = 1000
    x = torch.randn(batch, channels, length)
    model = get_model("ECG_CNN_V3", in_channels=channels, num_classes=len(CLASS_NAMES))
    model.eval()
    with torch.no_grad():
        out = model(x)
    # Expected shape (batch, num_classes)
    assert out.shape == (batch, len(CLASS_NAMES))

def test_gradcam_output_shape():
    # Import GradCAM implementation (assume function gradcam_heatmap in src.explainability)
    from src.explainability.gradcam import generate_gradcam
    batch = 1
    channels = 12
    length = 1000
    x = torch.randn(batch, channels, length)
    model = get_model("ECG_CNN_V3", in_channels=channels, num_classes=len(CLASS_NAMES))
    heatmap = generate_gradcam(model, x)
    # Heatmap should have shape (batch, 1, length, channels) or similar; we just check rank
    assert heatmap.ndim >= 3
