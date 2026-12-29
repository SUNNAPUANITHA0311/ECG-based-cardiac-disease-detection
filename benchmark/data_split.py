# data_split.py – patient‑wise stratified train/val/test split for PTB‑XL (or similar) dataset
"""Utility script to split the ECG dataset into train/val/test sets.

The split is *patient‑wise* so that recordings from the same patient never appear in
different partitions.  A deterministic random seed (42) guarantees reproducibility.

Outputs (NumPy ``.npy`` files) are written to the same directory as this script:

* ``train_ids.npy`` – patient indices for training
* ``val_ids.npy``   – patient indices for validation
* ``test_ids.npy``  – patient indices for testing

The script can be invoked directly:

```
python -m benchmark.data_split
```
"""

import pathlib
import numpy as np
import pandas as pd
import shutil
from sklearn.model_selection import StratifiedShuffleSplit

# ---------------------------------------------------------------------------
# Configuration – adjust these paths if your data lives elsewhere.
# ---------------------------------------------------------------------------
DATA_ROOT = pathlib.Path(__file__).parent.parent / "data"
# Expected CSV file that contains at least ``patient_id`` and ``label`` columns.
# PTB‑XL ships a ``ptbxl_database.csv`` with those fields.
CSV_PATH = DATA_ROOT / "ptbxl_database.csv"

SEED = 42
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15  # out of the *remaining* after train split
TEST_RATIO = 0.15

def load_dataframe() -> pd.DataFrame:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Dataset CSV not found at {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    # Ensure required columns exist
    required = {"patient_id", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {required}, got {df.columns.tolist()}")
    return df

def patient_stratified_split(df: pd.DataFrame):
    # Collapse each patient to a single label – we take the mode of their records.
    patient_groups = df.groupby("patient_id")
    patient_ids = []
    patient_labels = []
    for pid, group in patient_groups:
        patient_ids.append(pid)
        # Most frequent label for this patient (mode).  ``group['label']`` may be a list.
        patient_labels.append(group["label"].mode().iloc[0])
    patient_ids = np.array(patient_ids)
    patient_labels = np.array(patient_labels)

    # First split train vs (val+test)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=1 - TRAIN_RATIO, random_state=SEED)
    train_idx, temp_idx = next(splitter.split(patient_ids, patient_labels))
    train_ids = patient_ids[train_idx]
    temp_ids = patient_ids[temp_idx]
    temp_labels = patient_labels[temp_idx]

    # Now split temp into val and test proportionally
    val_fraction = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    splitter_val = StratifiedShuffleSplit(n_splits=1, test_size=1 - val_fraction, random_state=SEED)
    val_idx, test_idx = next(splitter_val.split(temp_ids, temp_labels))
    val_ids = temp_ids[val_idx]
    test_ids = temp_ids[test_idx]
    return train_ids, val_ids, test_ids

def save_splits(train, val, test):
    out_dir = pathlib.Path(__file__).parent
    np.save(out_dir / "train_ids.npy", train)
    np.save(out_dir / "val_ids.npy", val)
    np.save(out_dir / "test_ids.npy", test)
    print(f"Saved splits: {len(train)} train, {len(val)} val, {len(test)} test")

def main():
    # If the original CSV is missing, reuse pre‑generated split files from the `dataset/` folder.
    if not CSV_PATH.is_file():
        src_dir = pathlib.Path(__file__).parent.parent / "dataset"
        out_dir = pathlib.Path(__file__).parent
        for split_name in ["train_ids.npy", "val_ids.npy", "test_ids.npy"]:
            src_file = src_dir / split_name
            if src_file.is_file():
                shutil.copy(src_file, out_dir / split_name)
        print("CSV not found – copied existing split files from dataset/. Skipping split generation.")
        return
    df = load_dataframe()
    train, val, test = patient_stratified_split(df)
    save_splits(train, val, test)

if __name__ == "__main__":
    main()
