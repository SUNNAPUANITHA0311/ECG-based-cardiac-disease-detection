"""
Unit and Integration Tests for Multi-Checkpoint Inference, Live 1D Grad-CAM,
App Compilation, and Real PhysioNet PTB-XL WFDB Ingestion Pipeline.
"""

import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import predict
from predict import load_ecg_model, predict_ecg, CLASS_NAMES
from src.explainability.grad_cam import GradCAM1D, plot_ecg_gradcam
from src.ptbxl_loader import build_ptbxl_splits


class TestAppAndPTBXLIntegration(unittest.TestCase):
    def test_01_multi_checkpoint_cache_switching(self):
        """Verify load_ecg_model switches checkpoints cleanly when model_path changes."""
        legacy_ckpt = PROJECT_DIR / "models" / "ecg_federated_weighted_best.pth"
        fed_cwa_ckpt = PROJECT_DIR / "results" / "federated_suite" / "fed_cwa_non_iid" / "best_global_model.pth"

        self.assertTrue(legacy_ckpt.exists(), "Legacy checkpoint missing")
        self.assertTrue(fed_cwa_ckpt.exists(), "Fed-CWA checkpoint missing")

        m_legacy = load_ecg_model(str(legacy_ckpt))
        w_legacy = m_legacy.classifier.weight.detach().clone()
        self.assertEqual(predict._CACHED_MODEL_PATH, os.path.abspath(str(legacy_ckpt)))

        m_fed = load_ecg_model(str(fed_cwa_ckpt))
        w_fed = m_fed.classifier.weight.detach().clone()
        self.assertEqual(predict._CACHED_MODEL_PATH, os.path.abspath(str(fed_cwa_ckpt)))

        # Distinct checkpoints must produce distinct loaded weights
        self.assertFalse(torch.allclose(w_legacy, w_fed))

    def test_02_live_gradcam_dashboard_pipeline(self):
        """Verify predict_ecg + GradCAM1D + plot_ecg_gradcam workflow used in app.py."""
        fed_cwa_ckpt = PROJECT_DIR / "results" / "federated_suite" / "fed_cwa_non_iid" / "best_global_model.pth"
        sample = np.load(PROJECT_DIR / "sample_ecg_uploads" / "patient_03_Myocardial_Infarction.npy")

        res = predict_ecg(sample, model_path=str(fed_cwa_ckpt))
        model = load_ecg_model(str(fed_cwa_ckpt))
        tensor = torch.tensor(res["preprocessed_signal"], dtype=torch.float32).unsqueeze(0).permute(0, 2, 1)
        pred_idx = CLASS_NAMES.index(res["predicted_class"])

        grad_cam = GradCAM1D(model)
        try:
            heatmap, _, _ = grad_cam.generate_heatmap(tensor, target_class=pred_idx)
            stability = grad_cam.check_stability(tensor, target_class=pred_idx, noise_std=0.02, n_trials=2)
        finally:
            grad_cam.remove_hooks()

        self.assertEqual(heatmap.shape, (1000,))
        self.assertGreater(stability["mean_stability_correlation"], 0.70)

        fig = plot_ecg_gradcam(res["preprocessed_signal"], heatmap, res["class_name"], res["confidence"])
        self.assertIsNotNone(fig)

    def test_03_ptbxl_wfdb_loader_patient_split_and_decimation(self):
        """Verify src/ptbxl_loader.py reads WFDB records, downsamples 500 Hz, and enforces patient-wise splits."""
        lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        rng = np.random.default_rng(42)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            rec_dir = root / "records500" / "00000"
            rec_dir.mkdir(parents=True, exist_ok=True)

            # Create 3 synthetic 500 Hz WFDB records assigned to Train (fold 1), Val (fold 9), Test (fold 10)
            records_meta = [
                (1, 101, 1, "{'NORM': 100.0}", "records500/00000/00001_hr"),
                (2, 102, 9, "{'IMI': 100.0}", "records500/00000/00002_hr"),
                (3, 103, 10, "{'LVH': 100.0}", "records500/00000/00003_hr"),
            ]
            for ecg_id, _, _, _, rel_path in records_meta:
                sig = rng.normal(0.0, 0.5, size=(5000, 12)).astype(np.float64)
                wfdb.wrsamp(
                    record_name=Path(rel_path).name,
                    fs=500,
                    units=["mV"] * 12,
                    sig_name=lead_names,
                    p_signal=sig,
                    fmt=["16"] * 12,
                    write_dir=str(rec_dir),
                )

            db_df = pd.DataFrame(
                [
                    {
                        "ecg_id": ecg_id,
                        "patient_id": pid,
                        "strat_fold": fold,
                        "scp_codes": scp,
                        "filename_lr": f"records100/00000/{ecg_id:05d}_lr",
                        "filename_hr": hr_path,
                    }
                    for ecg_id, pid, fold, scp, hr_path in records_meta
                ]
            ).set_index("ecg_id")
            db_df.to_csv(root / "ptbxl_database.csv")

            scp_df = pd.DataFrame(
                [
                    {"code": "NORM", "diagnostic": 1, "diagnostic_class": "NORM"},
                    {"code": "IMI", "diagnostic": 1, "diagnostic_class": "MI"},
                    {"code": "LVH", "diagnostic": 1, "diagnostic_class": "HYP"},
                ]
            ).set_index("code")
            scp_df.to_csv(root / "scp_statements.csv")

            out_dir = root / "processed"
            out = build_ptbxl_splits(root, output_dir=out_dir, prefer_lr=True)

            self.assertEqual(out["X_train"].shape, (1, 1000, 12))
            self.assertEqual(out["X_val"].shape, (1, 1000, 12))
            self.assertEqual(out["X_test"].shape, (1, 1000, 12))
            self.assertEqual(int(out["y_train"][0]), CLASS_NAMES.index("NORM"))
            self.assertEqual(int(out["y_val"][0]), CLASS_NAMES.index("MI"))
            self.assertEqual(int(out["y_test"][0]), CLASS_NAMES.index("HYP"))
            self.assertEqual(out["summary"]["patient_overlap_pairs"], {"train_val": 0, "train_test": 0, "val_test": 0})
            self.assertTrue((out_dir / "ptbxl_ingestion_summary.json").exists())

    def test_04_app_compiles_cleanly(self):
        """Verify app.py has valid Python syntax after UI upgrades."""
        app_path = PROJECT_DIR / "app.py"
        compiled = py_compile.compile(str(app_path), doraise=True)
        self.assertIsNotNone(compiled)


if __name__ == "__main__":
    unittest.main(verbosity=2)
