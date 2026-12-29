"""
Comprehensive Automated Test Suite for ECG Cardiac Disease Prediction System
Verifies:
1. Model Architecture & Checkpoint Loading
2. Inference Pipeline & Probability Calibration
3. Input Shape Handling & Error Handling
4. Dataset Loading & Dimension Integrity
5. RAG Pipeline: Document Loading, Chunking, Retrieval, Answer Generation
6. Evaluation Pipeline & Artifact Integrity
"""

import os
import sys
import unittest
import numpy as np
import torch

# Add project root to sys.path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

RAG_DIR = os.path.join(PROJECT_DIR, "rag")
if RAG_DIR not in sys.path:
    sys.path.insert(0, RAG_DIR)

from predict import load_ecg_model, predict_ecg, CLASS_NAMES, ECG_CNN_V3
from retriever import create_retriever, retrieve_documents
from answer_generator import generate_answer
from document_loader import load_documents
from text_chunker import split_text

class TestECGPredictionSystem(unittest.TestCase):
    def setUp(self):
        self.project_dir = PROJECT_DIR
        self.model_path = os.path.join(PROJECT_DIR, "models", "ecg_federated_weighted_best.pth")
        self.x_test_path = os.path.join(PROJECT_DIR, "X_test.npy")
        self.y_test_path = os.path.join(PROJECT_DIR, "y_test.npy")
        self.medical_docs_dir = os.path.join(PROJECT_DIR, "medical_docs")

    def test_01_checkpoint_and_model_loading(self):
        """Verify model weights load successfully into ECG_CNN_V3."""
        self.assertTrue(os.path.exists(self.model_path), f"Checkpoint missing: {self.model_path}")
        model = load_ecg_model(self.model_path)
        self.assertIsInstance(model, ECG_CNN_V3)
        self.assertFalse(model.training, "Model should be in eval() mode")

    def test_02_dataset_integrity(self):
        """Verify X_test and y_test exist, have correct shapes and types."""
        self.assertTrue(os.path.exists(self.x_test_path), "X_test.npy missing")
        self.assertTrue(os.path.exists(self.y_test_path), "y_test.npy missing")
        
        X_test = np.load(self.x_test_path)
        y_test = np.load(self.y_test_path)

        self.assertEqual(len(X_test), len(y_test), "X_test and y_test lengths must match")
        self.assertEqual(X_test.shape[1:], (1000, 12), f"Expected (N, 1000, 12), got {X_test.shape}")
        self.assertTrue(np.all(np.isin(y_test, [0, 1, 2, 3, 4])), "Labels must be in range 0..4")

    def test_03_inference_output_format(self):
        """Verify single ECG prediction outputs correct keys and calibrated probabilities."""
        sample = np.random.randn(1000, 12).astype(np.float32)
        res = predict_ecg(sample)

        self.assertIn("predicted_class", res)
        self.assertIn("class_name", res)
        self.assertIn("confidence", res)
        self.assertIn("probabilities", res)
        self.assertIn("disclaimer", res)

        self.assertIn(res["predicted_class"], CLASS_NAMES)
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)

        # Probabilities sum to ~1.0
        prob_sum = sum(res["probabilities"].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=4)

    def test_04_shape_flexibility(self):
        """Verify inference accepts both (1000, 12) and (12, 1000)."""
        sample_1000_12 = np.random.randn(1000, 12).astype(np.float32)
        sample_12_1000 = np.random.randn(12, 1000).astype(np.float32)

        res1 = predict_ecg(sample_1000_12)
        res2 = predict_ecg(sample_12_1000)

        self.assertIn(res1["predicted_class"], CLASS_NAMES)
        self.assertIn(res2["predicted_class"], CLASS_NAMES)

    def test_05_invalid_input_handling(self):
        """Verify proper error raised for invalid shapes."""
        invalid_sample = np.random.randn(500, 8).astype(np.float32)
        with self.assertRaises(ValueError):
            predict_ecg(invalid_sample)

    def test_06_rag_document_loader(self):
        """Verify medical text documents load correctly."""
        self.assertTrue(os.path.exists(self.medical_docs_dir), "medical_docs/ directory missing")
        docs = load_documents(self.medical_docs_dir)
        self.assertGreater(len(docs), 0, "No documents were loaded from medical_docs/")
        for doc in docs:
            self.assertIn("text", doc)
            self.assertIn("source", doc)
            self.assertGreater(len(doc["text"].strip()), 50)

    def test_07_rag_text_chunking(self):
        """Verify chunking produces coherent text segments."""
        sample_text = "## 1. Test Condition\nThis is a test. It has multiple sentences. It should split nicely.\n\n## 2. Next Section\nMore details here."
        chunks = split_text(sample_text, chunk_size=100)
        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertIsInstance(chunk, str)

    def test_08_rag_retrieval_and_answer_generation(self):
        """Verify end-to-end RAG retriever and answer assembly."""
        all_chunks, vectorizer, chunk_vectors = create_retriever()
        self.assertGreater(len(all_chunks), 0)

        query = "What is a myocardial infarction?"
        results = retrieve_documents(query, all_chunks, vectorizer, chunk_vectors, top_k=2)

        self.assertGreater(len(results), 0, "Retrieval failed to find relevant chunks")
        self.assertIn("text", results[0])
        self.assertIn("score", results[0])
        self.assertIn("source", results[0])

        answer = generate_answer(query, results)
        self.assertIn("myocardial infarction", answer.lower())
        self.assertIn("educational", answer.lower())

    def test_09_evaluation_artifacts(self):
        """Verify evaluation output files exist in results/."""
        results_dir = os.path.join(PROJECT_DIR, "results")
        metrics_file = os.path.join(results_dir, "metrics.json")
        csv_file = os.path.join(results_dir, "classification_report.csv")
        txt_file = os.path.join(results_dir, "evaluation_report.txt")

        self.assertTrue(os.path.exists(metrics_file), "results/metrics.json missing")
        self.assertTrue(os.path.exists(csv_file), "results/classification_report.csv missing")
        self.assertTrue(os.path.exists(txt_file), "results/evaluation_report.txt missing")

    def test_10_flatline_rejection(self):
        """Verify flatline/constant input is safely rejected."""
        flatline = np.zeros((1000, 12), dtype=np.float32)
        with self.assertRaises(ValueError):
            predict_ecg(flatline)

    def test_11_synthetic_and_reliability_checks(self):
        """Verify out-of-distribution / synthetic signals trigger reliability warnings."""
        synthetic_low_amp = (np.random.randn(1000, 12) * 0.05).astype(np.float32)
        res = predict_ecg(synthetic_low_amp)
        self.assertFalse(res["is_reliable"])
        self.assertIsNotNone(res["reliability_warning"])
        self.assertGreater(len(res["reliability_issues"]), 0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
