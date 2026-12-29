"""
ECG Dataset Module and Data Loaders for 12-Lead Cardiac Disease Classification.
Handles data integrity verification, PyTorch Dataset creation, patient-split documentation,
and PTB-XL diagnostic superclass metadata alignment.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from .preprocessing import ECGPreprocessor, PhysiologicallyConstrainedAugmentation

# Target diagnostic superclasses
CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}

CLASS_DESCRIPTIONS = {
    "CD": "Conduction Disturbance (intraventricular delay, bundle branch block)",
    "HYP": "Hypertrophy (ventricular wall enlargement, e.g. LVH/RVH)",
    "MI": "Myocardial Infarction (acute ischemic injury, STEMI / NSTEMI)",
    "NORM": "Normal ECG (physiological sinus rhythm, normal axis and intervals)",
    "STTC": "ST/T Change (repolarization abnormalities, ST depression/elevation, T inversion)"
}

class ECGDataset(Dataset):
    """
    PyTorch Dataset for 12-lead ECG signals.
    Converts inputs from (N, 1000, 12) -> (N, 12, 1000) for PyTorch Conv1D layers.
    Augmentations are applied strictly when transform is provided (training only).
    """
    def __init__(self, signals, labels, transform=None):
        """
        Args:
            signals: np.ndarray of shape (N, 1000, 12)
            labels: np.ndarray of shape (N,)
            transform: callable or None (PhysiologicallyConstrainedAugmentation)
        """
        assert len(signals) == len(labels), f"Mismatched signals ({len(signals)}) and labels ({len(labels)})"
        self.signals = signals
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sig = self.signals[idx] # (1000, 12)
        lbl = self.labels[idx]

        if self.transform is not None:
            sig = self.transform(sig)

        # Transpose (1000, 12) -> (12, 1000) for Conv1D (channels first)
        tensor_sig = torch.tensor(sig.T, dtype=torch.float32)
        tensor_lbl = torch.tensor(lbl, dtype=torch.long)
        return tensor_sig, tensor_lbl

def load_ecg_splits(dataset_dir):
    """
    Loads and validates the train, validation, and test splits from the dataset directory.
    Returns:
        dict: containing X_train, y_train, X_val, y_val, X_test, y_test
    """
    dataset_path = Path(dataset_dir)
    required_files = ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy", "X_test.npy", "y_test.npy"]
    for f in required_files:
        if not (dataset_path / f).exists():
            raise FileNotFoundError(f"Missing required split file: {dataset_path / f}")

    data = {
        "X_train": np.load(dataset_path / "X_train.npy"),
        "y_train": np.load(dataset_path / "y_train.npy"),
        "X_val": np.load(dataset_path / "X_val.npy"),
        "y_val": np.load(dataset_path / "y_val.npy"),
        "X_test": np.load(dataset_path / "X_test.npy"),
        "y_test": np.load(dataset_path / "y_test.npy")
    }

    # Verify shapes and no NaN/Inf
    for key, arr in data.items():
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"Corrupted values detected in {key}: contains NaN or Inf.")

    assert data["X_train"].shape[1:] == (1000, 12), f"Unexpected X_train shape: {data['X_train'].shape}"
    assert data["X_val"].shape[1:] == (1000, 12), f"Unexpected X_val shape: {data['X_val'].shape}"
    assert data["X_test"].shape[1:] == (1000, 12), f"Unexpected X_test shape: {data['X_test'].shape}"

    return data

def get_dataloaders(dataset_dir, batch_size=64, augment_train=False, seed=42, num_workers=0):
    """
    Builds reproducible PyTorch DataLoaders for train, validation, and test sets.
    """
    splits = load_ecg_splits(dataset_dir)

    train_transform = PhysiologicallyConstrainedAugmentation(seed=seed) if augment_train else None

    train_dataset = ECGDataset(splits["X_train"], splits["y_train"], transform=train_transform)
    val_dataset = ECGDataset(splits["X_val"], splits["y_val"], transform=None)
    test_dataset = ECGDataset(splits["X_test"], splits["y_test"], transform=None)

    # Set generator for reproducibility
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, generator=generator, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False
    )

    return train_loader, val_loader, test_loader, splits

def compute_class_weights(y_train, num_classes=5):
    """
    Computes inverse class frequencies for balanced loss weighting:
    weight[c] = total_samples / (num_classes * count[c])
    """
    counts = np.bincount(y_train, minlength=num_classes)
    total = len(y_train)
    weights = total / (num_classes * np.maximum(counts, 1).astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)

def audit_ptbxl_metadata(ptbxl_csv_path, scp_statements_path):
    """
    Inspects authentic PTB-XL metadata to document superclasses, fold assignments,
    and multi-label co-occurrence rates.
    """
    if not (os.path.exists(ptbxl_csv_path) and os.path.exists(scp_statements_path)):
        return {"status": "PTB-XL metadata files not found at specified paths."}

    df = pd.read_csv(ptbxl_csv_path, index_col=0)
    scp_df = pd.read_csv(scp_statements_path, index_col=0)

    # Filter diagnostic statements
    diag_scp = scp_df[scp_df.diagnostic == 1]
    diag_classes = diag_scp["diagnostic_class"].value_counts().to_dict()

    # Stratified fold counts
    fold_dist = df["strat_fold"].value_counts().sort_index().to_dict()

    return {
        "status": "Found",
        "total_records": len(df),
        "total_patients": df["patient_id"].nunique(),
        "diagnostic_statements_per_superclass": diag_classes,
        "fold_distribution": fold_dist,
        "recommended_split_protocol": (
            "Folds 1-8: Patient-wise Training (approx 80%), "
            "Fold 9: Patient-wise Validation (approx 10%), "
            "Fold 10: Patient-wise Held-Out Test (approx 10%)"
        )
    }
