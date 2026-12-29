"""
ECG Prediction Module
Loads the trained federated model checkpoint and performs validated, standardized inference
on 12-lead ECG signals (1000 time points x 12 leads).

Includes:
- Robust input format and dimension validation
- Flatline / dead electrode detection
- Signal quality and Out-of-Distribution (OOD) reliability assessment
- Lead-wise z-score standardization to match clinical CNN training distribution
"""

import os
import torch
import torch.nn as nn
import numpy as np

# Lead names for 12-lead clinical ECGs
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Define the ECG CNN architecture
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

# Class mappings and medical descriptions
CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]
CLASS_DETAILS = {
    "CD": {
        "name": "Conduction Disturbance",
        "description": "Abnormal electrical conduction delay in the heart (such as bundle branch block or fascicular delay), altering the timing and spread of ventricular depolarization.",
        "ecg_findings": "Widened QRS complexes (>120 ms), notched or slurred R waves, bundle branch block morphologies, or altered electrical axis.",
        "clinical_guidance": "Electrophysiology consultation is recommended to assess conduction system disease and determine the need for continuous rhythm monitoring or pacing."
    },
    "HYP": {
        "name": "Hypertrophy",
        "description": "Enlargement or thickening of the myocardial heart muscle (commonly Left Ventricular Hypertrophy), typically resulting from chronic hypertension or aortic valve disease.",
        "ecg_findings": "High QRS voltages (e.g. Sokolow-Lyon criteria: S in V1 + R in V5/V6 > 35 mm), left axis deviation, and secondary repolarization strain patterns.",
        "clinical_guidance": "Echocardiography is indicated to quantitatively evaluate ventricular chamber dimensions, wall thickness, and systolic/diastolic pumping function."
    },
    "MI": {
        "name": "Myocardial Infarction",
        "description": "Acute or evolving ischemic myocardial injury caused by acute occlusion of one or more coronary arteries, resulting in localized heart muscle necrosis.",
        "ecg_findings": "Regional ST-segment elevations or depressions, hyperacute or inverted T-waves, and development of pathological Q-waves in anatomically contiguous leads.",
        "clinical_guidance": "Emergency medical evaluation is urgent. Serial high-sensitivity cardiac troponins and emergent coronary angiography/reperfusion should be considered if acute coronary syndrome is suspected."
    },
    "NORM": {
        "name": "Normal ECG",
        "description": "Expected physiological cardiac electrical pattern with sinus rhythm, normal axis, standard PR interval, normal QRS duration, and physiological repolarization.",
        "ecg_findings": "Consistent P-waves followed by narrow QRS complexes (60-100 ms), normal PR interval (120-200 ms), normal ST segment at isoelectric baseline, and upright T waves.",
        "clinical_guidance": "Maintain routine cardiovascular health and regular physical check-ups. Note that a normal resting ECG does not rule out intermittent arrhythmias or early coronary disease."
    },
    "STTC": {
        "name": "ST/T Change",
        "description": "Non-specific or ischemic repolarization abnormalities involving the ST-segment or T-wave, reflecting myocardial ischemia, strain, electrolyte imbalance, or drug effects.",
        "ecg_findings": "ST-segment depressions, horizontal/downsloping ST deviations, T-wave flattening, biphasic T-waves, or symmetric T-wave inversions.",
        "clinical_guidance": "Correlation with current symptoms, serial ECGs, electrolyte panels (potassium, calcium, magnesium), and review of cardiac medications are recommended."
    }
}

# Module-level model cache
_CACHED_MODEL = None
_CACHED_MODEL_PATH = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_ecg_model(model_path=None):
    """Loads and caches the trained ECG CNN model for the requested checkpoint path."""
    global _CACHED_MODEL, _CACHED_MODEL_PATH

    if model_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, "models", "ecg_federated_weighted_best.pth")

    resolved_path = os.path.abspath(str(model_path))

    if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == resolved_path:
        return _CACHED_MODEL

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {resolved_path}")

    model = ECG_CNN_V3(num_classes=5)
    try:
        checkpoint = torch.load(resolved_path, map_location=_DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(resolved_path, map_location=_DEVICE)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(_DEVICE)
    model.eval()
    _CACHED_MODEL = model
    _CACHED_MODEL_PATH = resolved_path
    return _CACHED_MODEL


def validate_and_preprocess_ecg(ecg_signal):
    """
    Validates, analyzes signal quality, and applies lead-wise z-score standardization.
    
    Expected input shape: (1000, 12) or (12, 1000).
    Returns:
        tuple (standardized_signal, is_reliable, reliability_issues, signal_metrics)
    Raises:
        ValueError if input is malformed, non-numeric, or a flatline.
    """
    # 1. Type validation
    if not isinstance(ecg_signal, np.ndarray):
        ecg_signal = np.array(ecg_signal, dtype=np.float32)

    # 2. Check for NaN or Inf
    if np.isnan(ecg_signal).any():
        raise ValueError("Invalid ECG signal: Data contains NaN (Not a Number) values. Please check data formatting.")
    if np.isinf(ecg_signal).any():
        raise ValueError("Invalid ECG signal: Data contains infinite (Inf) values. Please check data acquisition scaling.")

    # 3. Shape validation & transposition to (1000, 12)
    if ecg_signal.ndim == 2:
        if ecg_signal.shape == (12, 1000):
            signal_2d = ecg_signal.T
        elif ecg_signal.shape == (1000, 12):
            signal_2d = ecg_signal
        else:
            raise ValueError(f"Invalid dimensions {ecg_signal.shape}. Expected (1000, 12) or (12, 1000).")
    elif ecg_signal.ndim == 3:
        if ecg_signal.shape == (1, 12, 1000):
            signal_2d = ecg_signal[0].T
        elif ecg_signal.shape == (1, 1000, 12):
            signal_2d = ecg_signal[0]
        else:
            raise ValueError(f"Invalid 3D dimensions {ecg_signal.shape}. Expected (1, 1000, 12) or (1, 12, 1000).")
    else:
        raise ValueError(f"Expected 2D or 3D ECG array, got ndim={ecg_signal.ndim}")

    signal_2d = signal_2d.astype(np.float32)

    # 4. Flatline / constant signal check
    lead_stds = np.std(signal_2d, axis=0)
    if np.mean(lead_stds) < 1e-4 or np.sum(lead_stds < 1e-5) >= 6:
        raise ValueError("Constant or flatline signal detected (loss of telemetry / zero electrical activity). Signal cannot be classified.")

    # 5. Out-of-Distribution & Reliability Assessment
    raw_mean = float(np.mean(signal_2d))
    raw_std = float(np.std(signal_2d))
    
    # Compute average kurtosis across leads (measure of physiological QRS peakedness)
    kurtoses = []
    for i in range(12):
        var_i = float(np.var(signal_2d[:, i]))
        if var_i > 1e-6:
            k_val = float(((signal_2d[:, i] - np.mean(signal_2d[:, i]))**4).mean() / (var_i**2 + 1e-8))
            kurtoses.append(k_val)
        else:
            kurtoses.append(1.0)
    avg_kurtosis = float(np.mean(kurtoses))

    reliability_issues = []

    # Check uncalibrated amplitude
    if raw_std < 0.25:
        reliability_issues.append(f"Low raw signal amplitude (std={raw_std:.3f} mV < 0.25 mV). Typical of uncalibrated telemetry or synthetic signal generators.")
    elif raw_std > 15.0:
        reliability_issues.append(f"Excessively high signal amplitude (std={raw_std:.2f} mV > 15.0 mV), likely indicating baseline wander or severe motion artifact.")

    # Check peakedness
    if avg_kurtosis < 3.8:
        reliability_issues.append(f"Low QRS peakedness (kurtosis={avg_kurtosis:.2f} < 3.8). Characteristic of white/Gaussian noise or synthetic non-physiological signals.")

    # Check individual lead disconnections
    for i in range(12):
        if lead_stds[i] < 1e-4:
            reliability_issues.append(f"Possible electrode disconnection or flatline in lead {LEAD_NAMES[i]}.")

    is_reliable = (len(reliability_issues) == 0)

    # 6. Preprocessing: Clinical Lead-wise Z-score Standardization
    # Centers each lead to mean=0 and scales to std=1.0 to match the CNN's trained filter distribution
    means = np.mean(signal_2d, axis=0, keepdims=True)
    stds = np.std(signal_2d, axis=0, keepdims=True)
    stds = np.where(stds < 1e-6, 1.0, stds)
    standardized_signal = (signal_2d - means) / stds

    signal_metrics = {
        "raw_mean": raw_mean,
        "raw_std": raw_std,
        "avg_kurtosis": avg_kurtosis,
        "lead_stds": lead_stds.tolist()
    }

    return standardized_signal, is_reliable, reliability_issues, signal_metrics


def predict_ecg(ecg_signal, model_path=None):
    """
    Predict cardiac condition from an ECG signal.
    Expected input shape: (1000, 12) or (12, 1000).
    Returns dictionary with predicted class, full name, probabilities, reliability flags, and disclaimers.
    """
    model = load_ecg_model(model_path)

    # Validate, assess reliability, and standardize input
    standardized_signal, is_reliable, reliability_issues, signal_metrics = validate_and_preprocess_ecg(ecg_signal)

    # Shape to PyTorch Conv1d format: (batch_size=1, channels=12, sequence_length=1000)
    signal_tensor = torch.tensor(standardized_signal, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1)

    with torch.no_grad():
        outputs = model(signal_tensor.to(_DEVICE))
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        predicted_index = int(np.argmax(probabilities))

    pred_class = CLASS_NAMES[predicted_index]
    prob_dict = {CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))}

    warning_msg = None
    if not is_reliable:
        warning_msg = "Prediction may be unreliable. The uploaded ECG signal requires validation."

    return {
        "predicted_class": pred_class,
        "class_name": CLASS_DETAILS[pred_class]["name"],
        "description": CLASS_DETAILS[pred_class]["description"],
        "ecg_findings": CLASS_DETAILS[pred_class]["ecg_findings"],
        "clinical_guidance": CLASS_DETAILS[pred_class]["clinical_guidance"],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": prob_dict,
        "probabilities_list": probabilities.tolist(),
        "is_reliable": is_reliable,
        "reliability_issues": reliability_issues,
        "reliability_warning": warning_msg,
        "signal_metrics": signal_metrics,
        "preprocessed_signal": standardized_signal,
        "disclaimer": "This is an experimental deep learning prediction for educational and research purposes and is NOT a medical diagnosis."
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Testing ECG Prediction Module with Validation & Standardization")
    print("=" * 60)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    x_test_file = os.path.join(base_dir, "X_test.npy")
    y_test_file = os.path.join(base_dir, "y_test.npy")

    if os.path.exists(x_test_file) and os.path.exists(y_test_file):
        X_test = np.load(x_test_file)
        y_test = np.load(y_test_file)

        sample = X_test[0]
        result = predict_ecg(sample)

        actual_class = CLASS_NAMES[y_test[0]]
        print(f"\nSample 0 Results:")
        print(f"  Actual Label:    {actual_class} (Index: {y_test[0]})")
        print(f"  Predicted Class: {result['predicted_class']} ({result['class_name']})")
        print(f"  Confidence:      {result['confidence']*100:.2f}%")
        print(f"  Is Reliable:     {result['is_reliable']}")
        print(f"  Class Probabilities:")
        for cls, prob in result["probabilities"].items():
            print(f"    - {cls:<5}: {prob*100:6.2f}%")
    else:
        print("X_test.npy or y_test.npy not found in project directory.")
