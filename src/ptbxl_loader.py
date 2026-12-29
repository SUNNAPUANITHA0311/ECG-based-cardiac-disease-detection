"""
PTB-XL Real Clinical Dataset Ingestion and Patient-Wise Split Pipeline.

Converts PhysioNet PTB-XL WFDB waveform records into standardized (N, 1000, 12)
NumPy splits matching the CardioAI 5-superclass schema (CD, HYP, MI, NORM, STTC),
enforcing patient-wise separation via official strat_fold assignments
(Folds 1-8: Train, Fold 9: Validation, Fold 10: Held-Out Test).
"""

import ast
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import wfdb
except ImportError:  # pragma: no cover - optional dependency handled gracefully
    wfdb = None

from .dataset import CLASS_NAMES, CLASS_TO_IDX
from .preprocessing import ECGPreprocessor

PTBXL_LEAD_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def map_scp_codes_to_superclasses(scp_codes_raw, scp_diag_df, min_likelihood=0.0):
    """Map raw PTB-XL scp_codes string/dict to sorted unique diagnostic superclasses."""
    codes = ast.literal_eval(scp_codes_raw) if isinstance(scp_codes_raw, str) else dict(scp_codes_raw)
    superclasses = []
    for code, likelihood in codes.items():
        if likelihood >= min_likelihood and code in scp_diag_df.index:
            cls = scp_diag_df.loc[code, "diagnostic_class"]
            if isinstance(cls, str) and cls in CLASS_TO_IDX and cls not in superclasses:
                superclasses.append(cls)
    return sorted(superclasses)


def load_ptbxl_metadata(ptbxl_dir):
    """Load ptbxl_database.csv and diagnostic scp_statements.csv with superclass labels."""
    root = Path(ptbxl_dir)
    db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"
    if not db_path.exists() or not scp_path.exists():
        raise FileNotFoundError(f"PTB-XL metadata CSVs not found under: {root}")

    db = pd.read_csv(db_path, index_col="ecg_id")
    scp = pd.read_csv(scp_path, index_col=0)
    scp_diag = scp[scp["diagnostic"] == 1].copy()

    db = db.copy()
    db["diagnostic_superclasses"] = db["scp_codes"].apply(
        lambda raw: map_scp_codes_to_superclasses(raw, scp_diag)
    )
    return db, scp_diag


def _resolve_record_path(root, row, prefer_lr=True):
    """Find an existing WFDB record base path (without .hea/.dat extension)."""
    candidates = []
    if prefer_lr and "filename_lr" in row and pd.notna(row["filename_lr"]):
        candidates.append((str(row["filename_lr"]), 100))
    if "filename_hr" in row and pd.notna(row["filename_hr"]):
        candidates.append((str(row["filename_hr"]), 500))
    if not prefer_lr and "filename_lr" in row and pd.notna(row["filename_lr"]):
        candidates.append((str(row["filename_lr"]), 100))

    for rel_path, expected_fs in candidates:
        base = root / rel_path
        if base.with_suffix(".hea").exists() and base.with_suffix(".dat").exists():
            return base, expected_fs
    return None, None


def _align_leads_and_rate(signal, meta):
    """Align channels to standard 12-lead order and downsample 500 Hz -> 100 Hz if needed."""
    sig_names = [s.upper() for s in meta.get("sig_name", [])]
    if sig_names and all(lead in sig_names for lead in PTBXL_LEAD_NAMES):
        lead_order = [sig_names.index(lead) for lead in PTBXL_LEAD_NAMES]
        signal = signal[:, lead_order]

    fs = float(meta.get("fs", 100))
    if int(round(fs)) == 500 or signal.shape[0] == 5000:
        # Uniform 5:1 decimation from 500 Hz (5000 samples) -> 100 Hz (1000 samples)
        signal = signal[::5, :]

    return signal.astype(np.float32)


def build_ptbxl_splits(
    ptbxl_dir,
    output_dir=None,
    single_label_only=True,
    prefer_lr=True,
    max_records=None,
):
    """
    Build standardized train/val/test arrays from a PTB-XL directory on disk.

    Args:
        ptbxl_dir: Path to PTB-XL root containing ptbxl_database.csv and records*.
        output_dir: Optional directory where X_*.npy, y_*.npy, and metadata JSON are saved.
        single_label_only: Keep records belonging to exactly one diagnostic superclass (matching 5-class head).
        prefer_lr: Prefer native 100 Hz records100 waveforms before falling back to 500 Hz decimation.
        max_records: Optional cap for quick verification runs.

    Returns:
        dict with X_train, y_train, X_val, y_val, X_test, y_test arrays and summary statistics.
    """
    if wfdb is None:
        raise ImportError("wfdb is required to load PhysioNet PTB-XL waveform files.")

    root = Path(ptbxl_dir)
    db, _ = load_ptbxl_metadata(root)
    preprocessor = ECGPreprocessor()

    splits = {
        "train": {"X": [], "y": [], "patient_ids": []},
        "val": {"X": [], "y": [], "patient_ids": []},
        "test": {"X": [], "y": [], "patient_ids": []},
    }
    stats = {
        "total_metadata_rows": int(len(db)),
        "skipped_no_superclass": 0,
        "skipped_multi_label": 0,
        "missing_waveform_files": 0,
        "rejected_quality": 0,
        "loaded_records": 0,
    }

    for _, row in db.iterrows():
        superclasses = row["diagnostic_superclasses"]
        if not superclasses:
            stats["skipped_no_superclass"] += 1
            continue
        if single_label_only and len(superclasses) != 1:
            stats["skipped_multi_label"] += 1
            continue

        record_base, _ = _resolve_record_path(root, row, prefer_lr=prefer_lr)
        if record_base is None:
            stats["missing_waveform_files"] += 1
            continue

        sig, meta = wfdb.rdsamp(str(record_base))
        sig_100 = _align_leads_and_rate(sig, meta)
        try:
            clean_sig = preprocessor.preprocess_record(sig_100)
        except ValueError:
            stats["rejected_quality"] += 1
            continue

        fold = int(row["strat_fold"])
        split_key = "train" if fold <= 8 else ("val" if fold == 9 else "test")
        label = CLASS_TO_IDX[superclasses[0]] if single_label_only else [
            1 if cls in superclasses else 0 for cls in CLASS_NAMES
        ]

        splits[split_key]["X"].append(clean_sig)
        splits[split_key]["y"].append(label)
        splits[split_key]["patient_ids"].append(int(row["patient_id"]))
        stats["loaded_records"] += 1

        if max_records is not None and stats["loaded_records"] >= max_records:
            break

    result = {}
    for split_key in ("train", "val", "test"):
        xs = splits[split_key]["X"]
        ys = splits[split_key]["y"]
        result[f"X_{split_key}"] = (
            np.stack(xs, axis=0).astype(np.float32) if xs else np.empty((0, 1000, 12), dtype=np.float32)
        )
        result[f"y_{split_key}"] = np.asarray(ys, dtype=np.int64)
        stats[f"{split_key}_count"] = int(len(ys))
        stats[f"{split_key}_unique_patients"] = int(len(set(splits[split_key]["patient_ids"])))

    # Verify zero patient overlap across patient-wise strat_fold splits
    train_p = set(splits["train"]["patient_ids"])
    val_p = set(splits["val"]["patient_ids"])
    test_p = set(splits["test"]["patient_ids"])
    stats["patient_overlap_pairs"] = {
        "train_val": len(train_p & val_p),
        "train_test": len(train_p & test_p),
        "val_test": len(val_p & test_p),
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for key, arr in result.items():
            np.save(out / f"{key}.npy", arr)
        with open(out / "ptbxl_ingestion_summary.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

    result["summary"] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PhysioNet PTB-XL records to CardioAI NumPy splits.")
    parser.add_argument("--ptbxl_dir", required=True, help="Path to extracted PTB-XL directory")
    parser.add_argument("--output_dir", default="dataset_ptbxl", help="Output directory for X_*.npy / y_*.npy")
    parser.add_argument("--multi_label", action="store_true", help="Export 5-dim multi-hot labels instead of single-label")
    parser.add_argument("--max_records", type=int, default=None, help="Optional cap on loaded records")
    args = parser.parse_args()

    out_data = build_ptbxl_splits(
        ptbxl_dir=args.ptbxl_dir,
        output_dir=args.output_dir,
        single_label_only=not args.multi_label,
        max_records=args.max_records,
    )
    print(json.dumps(out_data["summary"], indent=2))
