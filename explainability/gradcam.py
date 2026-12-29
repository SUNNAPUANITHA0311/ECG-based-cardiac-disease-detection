# Grad-CAM implementation for 1‑D ECG CNN
import torch
import torch.nn.functional as F
import numpy as np

class GradCAM:
    """Compute Grad‑CAM heatmaps for 1‑D convolutional models.
    Usage:
        cam = GradCAM(model, target_layer="features.8")  # last conv layer index
        heatmap = cam.generate(input_tensor, class_idx=None)
    """
    def __init__(self, model: torch.nn.Module, target_layer: str):
        self.model = model.eval()
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            # grad_out is a tuple; we take the gradient w.r.t. the output of the layer
            self.gradients = grad_out[0].detach()

        # Resolve layer name
        layer = dict([*self.model.named_modules()])[self.target_layer]
        layer.register_forward_hook(forward_hook)
        layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """Return a normalized heatmap (numpy array) of shape (seq_len,).
        `input_tensor` should be of shape (1, C, L).
        """
        if input_tensor.ndim != 3:
            raise ValueError("Input tensor must be 3‑D (B, C, L)")
        self.model.zero_grad()
        outputs = self.model(input_tensor)
        if class_idx is None:
            class_idx = outputs.argmax(dim=1).item()
        score = outputs[:, class_idx]
        score.backward()
        # Grad-CAM formula
        grads = self.gradients.squeeze(0)   # (C, L)
        acts = self.activations.squeeze(0)  # (C, L)
        weights = grads.mean(dim=1)  # (C,)
        cam = (weights[:, None] * acts).sum(dim=0)  # (L,)
        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy()
