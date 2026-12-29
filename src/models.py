"""
Neural Network Architectures for 12-Lead ECG Classification.
Models:
1. ECG_CNN_V3: Baseline 1D CNN (38,821 parameters).
2. ResNet1D: 1D Residual Network with skip connections to mitigate gradient degradation.
3. InceptionTime1D: Multi-scale temporal convolutional network with parallel receptive field branches.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. Baseline 1D CNN (ECG_CNN_V3)
# =====================================================================
class ECG_CNN_V3(nn.Module):
    """
    Standard 3-Stage 1D Convolutional Neural Network baseline.
    Parameters: ~38,821.
    """
    def __init__(self, in_channels=12, num_classes=5, dropout_rate=0.35):
        super().__init__()
        self.features = nn.Sequential(
            # Stage 1: Broad receptive field for cardiac wave complexes (QRS)
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2), # Length 1000 -> 500

            # Stage 2: Intermediate features (ST segment, T wave)
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2), # Length 500 -> 250

            # Stage 3: Fine features
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            # Global Temporal Pooling
            nn.AdaptiveAvgPool1d(1)
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        feat = self.features(x)
        feat = feat.squeeze(-1)
        feat = self.dropout(feat)
        return self.classifier(feat)

    def get_last_conv_layer(self):
        """Returns reference to the final conv layer for Grad-CAM."""
        return self.features[8] # nn.Conv1d(64, 128, kernel_size=3, padding=1)

# =====================================================================
# 2. ResNet1D (Residual 1D CNN)
# =====================================================================
class ResBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class ResNet1D(nn.Module):
    """
    1D Residual Network with skip connections for deep temporal feature propagation.
    """
    def __init__(self, in_channels=12, num_classes=5, base_channels=32, dropout_rate=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2) # 1000 -> 500 -> 250
        )
        self.layer1 = ResBlock1D(base_channels, base_channels, stride=1)
        self.layer2 = ResBlock1D(base_channels, base_channels * 2, stride=2) # 250 -> 125
        self.layer3 = ResBlock1D(base_channels * 2, base_channels * 4, stride=2) # 125 -> 63
        self.layer4 = ResBlock1D(base_channels * 4, base_channels * 4, stride=1)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(base_channels * 4, num_classes)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.global_pool(out).squeeze(-1)
        out = self.dropout(out)
        return self.fc(out)

    def get_last_conv_layer(self):
        return self.layer4.conv2

# =====================================================================
# 3. InceptionTime1D (Multi-Scale Temporal Convolutional Network)
# =====================================================================
class InceptionModule1D(nn.Module):
    def __init__(self, in_channels, out_channels_per_branch=16, bottleneck_channels=16):
        super().__init__()
        self.use_bottleneck = in_channels > 1
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            conv_in = bottleneck_channels
        else:
            conv_in = in_channels

        # 3 parallel temporal receptive fields: small (9), medium (19), large (39)
        self.conv_small = nn.Conv1d(conv_in, out_channels_per_branch, kernel_size=9, padding=4, bias=False)
        self.conv_medium = nn.Conv1d(conv_in, out_channels_per_branch, kernel_size=19, padding=9, bias=False)
        self.conv_large = nn.Conv1d(conv_in, out_channels_per_branch, kernel_size=39, padding=19, bias=False)

        # Maxpool branch
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(in_channels, out_channels_per_branch, kernel_size=1, bias=False)

        self.bn = nn.BatchNorm1d(out_channels_per_branch * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.use_bottleneck:
            b_out = self.bottleneck(x)
        else:
            b_out = x

        out_s = self.conv_small(b_out)
        out_m = self.conv_medium(b_out)
        out_l = self.conv_large(b_out)
        out_p = self.conv_pool(self.maxpool(x))

        out = torch.cat([out_s, out_m, out_l, out_p], dim=1)
        return self.relu(self.bn(out))

class InceptionTime1D(nn.Module):
    """
    Multi-Scale InceptionTime Network capturing short, medium, and long rhythm patterns.
    """
    def __init__(self, in_channels=12, num_classes=5, num_modules=3, dropout_rate=0.3):
        super().__init__()
        modules = []
        cur_channels = in_channels
        for _ in range(num_modules):
            modules.append(InceptionModule1D(cur_channels, out_channels_per_branch=16, bottleneck_channels=16))
            cur_channels = 64 # 4 branches * 16

        self.inception_layers = nn.Sequential(*modules)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        out = self.inception_layers(x)
        out = self.global_pool(out).squeeze(-1)
        out = self.dropout(out)
        return self.fc(out)

    def get_last_conv_layer(self):
        last_mod = self.inception_layers[-1]
        return last_mod.conv_large

def get_model(model_name="ECG_CNN_V3", in_channels=12, num_classes=5, **kwargs):
    """Model factory function."""
    models = {
        "ECG_CNN_V3": ECG_CNN_V3,
        "ResNet1D": ResNet1D,
        "InceptionTime1D": InceptionTime1D
    }
    if model_name not in models:
        raise ValueError(f"Unknown model name '{model_name}'. Choose from: {list(models.keys())}")
    return models[model_name](in_channels=in_channels, num_classes=num_classes, **kwargs)
