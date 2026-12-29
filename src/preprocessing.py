"""
Standardized Preprocessing and Signal Quality Pipeline for 12-Lead ECG.
Reusable across training, validation, testing, and single-patient inference.

Specifications:
- 12 Standard Leads: ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
- Sampling Frequency: 100 Hz
- Duration: 10 seconds (1,000 timepoints)
- Normalization: Per-lead zero-mean unit-variance standardization (instance-level)
- Safety: NaN/Inf rejection, flatline rejection, telemetry failure warnings
"""

import numpy as np
import torch

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NUM_LEADS = 12
SEQUENCE_LENGTH = 1000

class ECGPreprocessor:
    """
    Unified preprocessor for 12-lead ECG signals.
    Ensures identical transformation across training, evaluation, and production inference.
    """
    def __init__(self, target_length=1000, num_leads=12, eps=1e-6):
        self.target_length = target_length
        self.num_leads = num_leads
        self.eps = eps

    def validate_input(self, signal):
        """
        Validates signal type, dimensions, and finite values.
        Returns:
            signal_2d: np.ndarray of shape (target_length, num_leads) i.e. (1000, 12)
        """
        if not isinstance(signal, np.ndarray):
            signal = np.asarray(signal, dtype=np.float32)

        if np.isnan(signal).any():
            raise ValueError("ECG signal contains NaN values. Check sensor connection or data conversion.")
        if np.isinf(signal).any():
            raise ValueError("ECG signal contains infinite values. Check amplifier gain/scaling.")

        # Harmonize dimensions to (1000, 12)
        if signal.ndim == 2:
            if signal.shape == (self.num_leads, self.target_length):
                signal_2d = signal.T
            elif signal.shape == (self.target_length, self.num_leads):
                signal_2d = signal
            else:
                raise ValueError(
                    f"Invalid 2D ECG shape: {signal.shape}. Expected ({self.target_length}, {self.num_leads}) "
                    f"or ({self.num_leads}, {self.target_length})."
                )
        elif signal.ndim == 3:
            if signal.shape == (1, self.num_leads, self.target_length):
                signal_2d = signal[0].T
            elif signal.shape == (1, self.target_length, self.num_leads):
                signal_2d = signal[0]
            else:
                raise ValueError(
                    f"Invalid 3D ECG shape: {signal.shape}. Expected (1, {self.target_length}, {self.num_leads}) "
                    f"or (1, {self.num_leads}, {self.target_length})."
                )
        else:
            raise ValueError(f"Expected 2D or 3D ECG array, got ndim={signal.ndim}")

        # Quality check: flatline / constant signal
        lead_stds = np.std(signal_2d, axis=0)
        if np.mean(lead_stds) < 1e-4 or np.sum(lead_stds < 1e-5) >= 6:
            raise ValueError(
                "Flatline or disconnected leads detected (standard deviation < 1e-4 across leads). "
                "Signal rejected for clinical safety."
            )

        return signal_2d.astype(np.float32)

    def standardize(self, signal_2d):
        """
        Lead-wise zero-mean, unit-variance standardization.
        Standardizes each lead independently: (x - mu) / (sigma + eps).
        Does not leak statistics across records.
        """
        mean = np.mean(signal_2d, axis=0, keepdims=True)
        std = np.std(signal_2d, axis=0, keepdims=True)
        std = np.where(std < self.eps, 1.0, std)
        return (signal_2d - mean) / std

    def preprocess_record(self, signal):
        """
        Full preprocessing pipeline for a single record.
        Returns:
            standardized_signal: np.ndarray of shape (1000, 12)
        """
        signal_2d = self.validate_input(signal)
        return self.standardize(signal_2d)

    def preprocess_for_model(self, signal, device=None):
        """
        Preprocesses and converts to PyTorch tensor formatted for Conv1D:
        Shape: (1, 12, 1000)
        """
        standardized = self.preprocess_record(signal)
        # Transpose (1000, 12) -> (12, 1000) and add batch dim -> (1, 12, 1000)
        tensor = torch.tensor(standardized.T, dtype=torch.float32).unsqueeze(0)
        if device is not None:
            tensor = tensor.to(device)
        return tensor

class PhysiologicallyConstrainedAugmentation:
    """
    Data augmentation for ECG training data ONLY.
    Applies medically realistic perturbations that preserve diagnostic morphologic features:
    - Baseline wander injection (low-frequency sinusoidal drift < 0.5 Hz)
    - Subtle sensor noise (Gaussian noise with SNR > 30 dB)
    - Mild amplitude scaling (0.9 to 1.1x)
    NEVER apply to validation or test data!
    """
    def __init__(self, p_wander=0.5, p_noise=0.5, p_scale=0.5, seed=None):
        self.p_wander = p_wander
        self.p_noise = p_noise
        self.p_scale = p_scale
        self.rng = np.random.default_rng(seed)

    def __call__(self, signal_2d):
        """
        Input: (1000, 12) standardized ECG
        Output: (1000, 12) augmented ECG
        """
        aug = signal_2d.copy()
        timepoints, leads = aug.shape

        # 1. Subtle baseline wander (respiratory artifact simulation)
        if self.rng.random() < self.p_wander:
            t = np.linspace(0, 10, timepoints)
            freq = self.rng.uniform(0.15, 0.35) # Respiratory rate: 9 - 21 breaths/min
            phase = self.rng.uniform(0, 2 * np.pi, size=(1, leads))
            amp = self.rng.uniform(0.02, 0.08, size=(1, leads))
            wander = amp * np.sin(2 * np.pi * freq * t[:, None] + phase)
            aug += wander

        # 2. Subtle thermal / electrode noise
        if self.rng.random() < self.p_noise:
            noise = self.rng.normal(0.0, 0.02, size=aug.shape)
            aug += noise

        # 3. Mild amplitude scaling
        if self.rng.random() < self.p_scale:
            scale_factor = self.rng.uniform(0.92, 1.08)
            aug *= scale_factor

        return aug.astype(np.float32)
