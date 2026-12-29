# Shared ECG model for both centralized and federated training
import torch
import torch.nn as nn

class ECG_CNN_V3(nn.Module):
    """1‑D convolutional network for 5‑class ECG classification.
    Mirrors the architecture used in the original training script.
    """
    def __init__(self, num_classes: int = 5):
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
        self.dropout = nn.Dropout(0.35)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        # x shape: (batch, 12, 1000)
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)
