"""
Comprehensive Unit and Integration Test Suite for ECG Research Pipeline.
Tests:
1. Preprocessor validation, lead standardization, shape transposition, and flatline safety.
2. Models (ECG_CNN_V3, ResNet1D, InceptionTime1D) forward pass integrity.
3. Federated learning partitioning (IID, Non-IID Dirichlet) and sample counts.
4. FedAvg and Fed-CWA parameter aggregation math.
5. Explainable AI: 1D Grad-CAM generation, heatmap normalization, and perturbation stability.
6. Source-Grounded Medical RAG: Corpus ingestion, chunking, retrieval relevance, and uncertainty refusal.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import torch

# Ensure project root in sys.path
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing import ECGPreprocessor, PhysiologicallyConstrainedAugmentation
from src.dataset import ECGDataset, compute_class_weights, CLASS_NAMES
from src.models import get_model, ECG_CNN_V3, ResNet1D, InceptionTime1D
from src.federated.partition import create_iid_partitions, create_non_iid_dirichlet_partitions
from src.federated.fed_avg import aggregate_fed_avg
from src.federated.imbalance_fl import aggregate_fed_cwa, compute_client_entropy_weights
from src.explainability.grad_cam import GradCAM1D
from src.rag.retriever import MedicalRAGRetriever
from src.rag.grounded_explainer import generate_grounded_explanation

class TestResearchPipeline(unittest.TestCase):
    def setUp(self):
        self.preprocessor = ECGPreprocessor()
        self.device = torch.device("cpu")

    def test_01_preprocessing_standardization_and_shapes(self):
        """Verify preprocessor handles (1000, 12) and (12, 1000) and produces unit variance."""
        raw_1000_12 = np.random.randn(1000, 12).astype(np.float32) * 2.5 + 1.0
        out = self.preprocessor.preprocess_record(raw_1000_12)
        self.assertEqual(out.shape, (1000, 12))
        self.assertAlmostEqual(float(out.mean()), 0.0, places=3)
        self.assertAlmostEqual(float(out.std()), 1.0, places=2)

        raw_12_1000 = raw_1000_12.T
        out_transposed = self.preprocessor.preprocess_record(raw_12_1000)
        self.assertEqual(out_transposed.shape, (1000, 12))

    def test_02_flatline_safety_rejection(self):
        """Verify flatline signal is rejected with ValueError."""
        flatline = np.zeros((1000, 12), dtype=np.float32)
        with self.assertRaises(ValueError):
            self.preprocessor.preprocess_record(flatline)

    def test_03_all_architectures_forward_pass(self):
        """Verify ECG_CNN_V3, ResNet1D, and InceptionTime1D accept (B, 12, 1000) and output (B, 5)."""
        x = torch.randn(2, 12, 1000)
        models = ["ECG_CNN_V3", "ResNet1D", "InceptionTime1D"]

        for m_name in models:
            m = get_model(m_name, in_channels=12, num_classes=5)
            m.eval()
            with torch.no_grad():
                out = m(x)
            self.assertEqual(out.shape, (2, 5), f"{m_name} failed expected output shape (2, 5)")

    def test_04_federated_iid_and_non_iid_partitioning(self):
        """Verify client partitioning partitions all training indices without loss or overlap."""
        dummy_y = np.repeat([0, 1, 2, 3, 4], 200) # 1000 samples
        num_clients = 5

        # Test IID
        iid_parts = create_iid_partitions(dummy_y, num_clients=num_clients, seed=42)
        all_indices = []
        for c, idxs in iid_parts.items():
            all_indices.extend(idxs)
            self.assertEqual(len(idxs), 200)
        self.assertEqual(len(set(all_indices)), 1000)

        # Test Non-IID Dirichlet
        non_iid_parts = create_non_iid_dirichlet_partitions(dummy_y, num_clients=num_clients, alpha=0.5, seed=42)
        all_non_iid = []
        for c, idxs in non_iid_parts.items():
            all_non_iid.extend(idxs)
        self.assertEqual(len(set(all_non_iid)), 1000)

    def test_05_fed_avg_and_fed_cwa_aggregation(self):
        """Verify parameter averaging across simulated client models."""
        m1 = get_model("ECG_CNN_V3")
        m2 = get_model("ECG_CNN_V3")

        # Set specific weight to verify arithmetic
        with torch.no_grad():
            m1.classifier.weight.fill_(1.0)
            m2.classifier.weight.fill_(3.0)

        # Equal sample counts -> expected average is 2.0
        agg_state = aggregate_fed_avg([m1, m2], [100, 100])
        self.assertAlmostEqual(float(agg_state["classifier.weight"][0, 0].item()), 2.0, places=4)

        # Fed-CWA aggregation
        dists = {0: [20, 20, 20, 20, 20], 1: [100, 0, 0, 0, 0]}
        agg_cwa, weights = aggregate_fed_cwa([m1, m2], [100, 100], dists)
        self.assertAlmostEqual(sum(weights), 1.0, places=4)
        # Client 0 with balanced distribution should have higher weight than client 1 with extreme single-class skew
        self.assertGreater(weights[0], weights[1])

    def test_06_grad_cam_1d_and_stability(self):
        """Verify 1D Grad-CAM saliency generation and stability check."""
        model = get_model("ECG_CNN_V3")
        model.eval()
        x = torch.randn(1, 12, 1000)

        grad_cam = GradCAM1D(model)
        heatmap, pred_class, conf = grad_cam.generate_heatmap(x)

        self.assertEqual(heatmap.shape, (1000,))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)
        self.assertIn(pred_class, [0, 1, 2, 3, 4])

        stability = grad_cam.check_stability(x, noise_std=0.01, n_trials=3)
        self.assertIn("mean_stability_correlation", stability)
        self.assertGreater(stability["mean_stability_correlation"], 0.5)
        grad_cam.remove_hooks()

    def test_07_medical_rag_retrieval_and_refusal(self):
        """Verify RAG retrieval for relevant query and refusal for out-of-domain query."""
        retriever = MedicalRAGRetriever()

        # In-domain query
        q_valid = "What is the Sokolow-Lyon voltage criterion for Left Ventricular Hypertrophy?"
        results, is_confident = retriever.retrieve(q_valid, top_k=2)
        self.assertTrue(is_confident)
        self.assertGreater(len(results), 0)

        res_obj = generate_grounded_explanation(q_valid, results, is_confident)
        self.assertEqual(res_obj["status"], "SUCCESS_GROUNDED")
        self.assertGreater(len(res_obj["citations"]), 0)

        # Out-of-domain query
        q_ood = "How to bake a blueberry pie at home?"
        results_ood, is_conf_ood = retriever.retrieve(q_ood, top_k=2)
        self.assertFalse(is_conf_ood)

        res_ood_obj = generate_grounded_explanation(q_ood, results_ood, is_conf_ood)
        self.assertEqual(res_ood_obj["status"], "REFUSAL_INSUFFICIENT_EVIDENCE")

if __name__ == "__main__":
    unittest.main(verbosity=2)
