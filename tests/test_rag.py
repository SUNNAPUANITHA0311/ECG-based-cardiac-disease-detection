"""
Unit and Integration Tests for Source-Grounded Medical RAG Package (src/rag).
Verifies:
1. Document corpus ingestion & verified clinical metadata registry (DOIs, issuing bodies).
2. Semantic section chunking & citation tagging.
3. N-gram TF-IDF retrieval scoring, top-k ranking, & confidence calibration.
4. Grounded clinical explanation synthesis with traceable citations.
5. Out-of-domain uncertainty refusal mechanism for patient safety.
6. Quantitative evaluation suite execution & metric logging.
"""

import os
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.rag.corpus import load_verified_medical_corpus, DOCUMENT_METADATA
from src.rag.chunker import split_document_semantically, build_chunked_knowledge_base
from src.rag.retriever import MedicalRAGRetriever
from src.rag.grounded_explainer import generate_grounded_explanation
from src.rag.evaluate_rag import evaluate_medical_rag, BENCHMARK_EVALUATION_QUERIES


class TestMedicalRAGPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs_dir = PROJECT_DIR / "medical_docs"
        cls.retriever = MedicalRAGRetriever(docs_folder=cls.docs_dir)

    def test_01_corpus_loading_and_metadata_registry(self):
        """Verify verified clinical documents load with authentic metadata and DOIs."""
        corpus = load_verified_medical_corpus(self.docs_dir)
        self.assertGreaterEqual(len(corpus), 4, "Expected at least 4 medical documents")

        filenames = [c["filename"] for c in corpus]
        self.assertIn("aha_acc_ecg_guidelines_2009_2018.txt", filenames)
        self.assertIn("esc_stemi_nstemi_guidelines.txt", filenames)
        self.assertIn("ecg_classes.txt", filenames)
        self.assertIn("heart_health.txt", filenames)

        for doc in corpus:
            meta = doc["metadata"]
            self.assertIn("title", meta)
            self.assertIn("issuing_body", meta)
            self.assertIn("year", meta)
            self.assertIn("doi", meta)
            self.assertIn("scope", meta)
            self.assertGreater(len(doc["text"].strip()), 100)

        # Check authentic guideline DOIs
        aha_meta = DOCUMENT_METADATA["aha_acc_ecg_guidelines_2009_2018.txt"]
        self.assertEqual(aha_meta["doi"], "10.1016/j.jacc.2008.12.013")
        esc_meta = DOCUMENT_METADATA["esc_stemi_nstemi_guidelines.txt"]
        self.assertEqual(esc_meta["doi"], "10.1093/eurheartj/ehx393")

    def test_02_semantic_section_chunking(self):
        """Verify chunker parses markdown sections and attaches citation tags."""
        sample_doc = {
            "filename": "test_guideline.txt",
            "text": (
                "# Guideline Title\n\n"
                "## Section 1: STEMI Criteria\n"
                "New ST-segment elevation measured at the J-point in contiguous leads.\n\n"
                "## Section 2: Conduction Delay\n"
                "QRS duration greater than 120 ms indicates bundle branch block."
            ),
            "metadata": {
                "title": "Clinical Cardiology Test Guideline",
                "issuing_body": "ESC",
                "year": "2023",
                "doi": "10.1093/eurheartj/ehad191"
            }
        }

        chunks = split_document_semantically(sample_doc, max_chunk_chars=400)
        self.assertGreaterEqual(len(chunks), 2)

        sections = [c["section"] for c in chunks]
        self.assertIn("Section 1: STEMI Criteria", sections)
        self.assertIn("Section 2: Conduction Delay", sections)

        for chunk in chunks:
            self.assertIn("citation", chunk)
            self.assertIn("ESC", chunk["citation"])
            self.assertIn("10.1093/eurheartj/ehad191", chunk["citation"])

    def test_03_retriever_initialization_and_chunk_count(self):
        """Verify retriever builds TF-IDF index across all corpus chunks."""
        self.assertIsNotNone(self.retriever.vectorizer)
        self.assertIsNotNone(self.retriever.chunk_vectors)
        self.assertEqual(len(self.retriever.chunks), self.retriever.chunk_vectors.shape[0])
        self.assertGreater(len(self.retriever.chunks), 25)

    def test_04_in_domain_cardiology_retrieval(self):
        """Verify clinically relevant cardiology queries return high similarity and confident=True."""
        test_queries = [
            ("What are the ESC J-point elevation cutoffs for diagnosing acute STEMI?", "Section 1: Definition and Cut-Off Criteria for ST-Segment Elevation Myocardial Infarction (STEMI)"),
            ("What are the diagnostic criteria for Left Bundle Branch Block?", "Section 1: Conduction Disturbances (CD)"),
            ("What are the Sokolow-Lyon criteria for Left Ventricular Hypertrophy?", "Section 2: Ventricular Hypertrophy (HYP)")
        ]

        for query, expected_section in test_queries:
            results, is_confident = self.retriever.retrieve(query, top_k=3)
            self.assertTrue(is_confident, f"Expected high confidence for query: {query}")
            self.assertGreater(len(results), 0)
            self.assertGreaterEqual(results[0]["score"], self.retriever.min_score)
            retrieved_sections = [r["section"] for r in results]
            self.assertIn(expected_section, retrieved_sections)

    def test_05_out_of_domain_adversarial_refusal(self):
        """Verify non-cardiac / adversarial queries are rejected with confident=False."""
        out_of_domain_queries = [
            "How do I bake sourdough bread with whole wheat flour?",
            "What is the capital city of Australia?",
            "Calculate mortgage interest for a thirty year fixed loan.",
            "Who won the Academy Award for Best Picture in 2020?"
        ]

        for ood_query in out_of_domain_queries:
            results, is_confident = self.retriever.retrieve(ood_query, top_k=3)
            self.assertFalse(is_confident, f"Expected refusal for OOD query: {ood_query}")
            if results:
                self.assertLess(results[0]["score"], self.retriever.min_score)

    def test_06_empty_and_whitespace_query_handling(self):
        """Verify empty and whitespace inputs return empty result safely."""
        res, conf = self.retriever.retrieve("", top_k=3)
        self.assertEqual(res, [])
        self.assertFalse(conf)

        res_ws, conf_ws = self.retriever.retrieve("    \t\n  ", top_k=3)
        self.assertEqual(res_ws, [])
        self.assertFalse(conf_ws)

    def test_07_grounded_explainer_evidence_synthesis(self):
        """Verify synthesis generates formatted response with inline citations and safety disclaimer."""
        query = "What are the ESC criteria for STEMI?"
        results, is_confident = self.retriever.retrieve(query, top_k=2)
        response = generate_grounded_explanation(
            query=query,
            retrieved_results=results,
            is_confident=is_confident,
            predicted_class="MI",
            model_confidence=0.985
        )

        self.assertEqual(response["status"], "SUCCESS_GROUNDED")
        self.assertIn("Predicted Cardiac Category MI", response["explanation"])
        self.assertIn("Evidence [1]", response["explanation"])
        self.assertIn("Mandatory Medical Safety Disclaimer", response["explanation"])
        self.assertEqual(len(response["citations"]), len(results))

        first_cit = response["citations"][0]
        self.assertIn("reference_index", first_cit)
        self.assertIn("document", first_cit)
        self.assertIn("section", first_cit)
        self.assertIn("relevance_score", first_cit)

    def test_08_grounded_explainer_refusal_mechanism(self):
        """Verify refusal status and patient safety notice when evidence is insufficient."""
        ood_query = "How do you repair a leaky kitchen faucet?"
        results, is_confident = self.retriever.retrieve(ood_query, top_k=2)
        response = generate_grounded_explanation(
            query=ood_query,
            retrieved_results=results,
            is_confident=is_confident
        )

        self.assertEqual(response["status"], "REFUSAL_INSUFFICIENT_EVIDENCE")
        self.assertIn("Clinical Knowledge Retrieval Notice", response["explanation"])
        self.assertIn("refuses to generate speculative recommendations", response["explanation"])
        self.assertEqual(response["citations"], [])

    def test_09_rag_evaluation_suite_execution(self):
        """Verify quantitative evaluation returns valid metrics and exports artifacts."""
        output_temp = PROJECT_DIR / "results" / "temp_test_rag_eval"
        summary, df = evaluate_medical_rag(retriever=self.retriever, output_dir=str(output_temp))

        self.assertIn("mean_precision_at_3", summary)
        self.assertIn("mean_reciprocal_rank_mrr", summary)
        self.assertIn("out_of_domain_refusal_accuracy", summary)

        self.assertGreaterEqual(summary["mean_reciprocal_rank_mrr"], 0.90)
        self.assertGreaterEqual(summary["mean_precision_at_3"], 0.70)
        self.assertEqual(summary["out_of_domain_refusal_accuracy"], 1.0)

        # Clean up temporary test artifacts
        import shutil
        if output_temp.exists():
            shutil.rmtree(output_temp)


if __name__ == "__main__":
    unittest.main(verbosity=2)

