"""Dataset module wrapper for the pip package.
The original implementation lives in `src.dataset`. This thin wrapper
re‑exports the public symbols so that `import ecg_federated.dataset` works
after installation.
"""

from src.dataset import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    CLASS_DESCRIPTIONS,
    ECGDataset,
    load_ecg_splits,
    get_dataloaders,
    compute_class_weights,
    audit_ptbxl_metadata,
)

__all__ = [
    "CLASS_NAMES",
    "CLASS_TO_IDX",
    "IDX_TO_CLASS",
    "CLASS_DESCRIPTIONS",
    "ECGDataset",
    "load_ecg_splits",
    "get_dataloaders",
    "compute_class_weights",
    "audit_ptbxl_metadata",
]
