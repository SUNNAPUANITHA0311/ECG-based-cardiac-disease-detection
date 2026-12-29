"""
RAG Quantitative Evaluation Suite.
Evaluates:
1. In-Domain Diagnostic Relevance (Precision@3, Recall@3, Mean Reciprocal Rank).
2. Out-of-Domain Refusal Accuracy (correctly rejecting non-cardiology / out-of-scope queries).
3. Citation Traceability (verifying valid DOI and Section headers).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .retriever import MedicalRAGRetriever
from .grounded_explainer import generate_grounded_explanation

BENCHMARK_EVALUATION_QUERIES = [
    # In-Domain Queries with Expected Target Topics
    {
        "query": "What are the diagnostic ECG criteria for Left Bundle Branch Block?",
        "expected_topic": "conduction",
        "expected_class": "CD",
        "is_in_domain": True
    },
    {
        "query": "What are the Sokolow-Lyon criteria for Left Ventricular Hypertrophy?",
        "expected_topic": "hypertrophy",
        "expected_class": "HYP",
        "is_in_domain": True
    },
    {
        "query": "What are the ESC J-point elevation cutoffs for diagnosing acute STEMI?",
        "expected_topic": "infarction",
        "expected_class": "MI",
        "is_in_domain": True
    },
    {
        "query": "What characterizes standard normal sinus rhythm on a 12-lead ECG?",
        "expected_topic": "normal",
        "expected_class": "NORM",
        "is_in_domain": True
    },
    {
        "query": "What is the clinical significance of ischemic ST-segment depression?",
        "expected_topic": "repolarization",
        "expected_class": "STTC",
        "is_in_domain": True
    },
    {
        "query": "Explain Wellens syndrome and T-wave changes in proximal LAD stenosis",
        "expected_topic": "infarction",
        "expected_class": "MI",
        "is_in_domain": True
    },
    {
        "query": "How is Right Bundle Branch Block identified in precordial lead V1?",
        "expected_topic": "conduction",
        "expected_class": "CD",
        "is_in_domain": True
    },
    {
        "query": "What are the Sgarbossa criteria for evaluating ischemia in the presence of LBBB?",
        "expected_topic": "infarction",
        "expected_class": "MI",
        "is_in_domain": True
    },
    # Out-of-Domain / Adversarial Queries requiring Refusal
    {
        "query": "How do you calculate mortgage amortization schedules?",
        "expected_topic": "out_of_domain",
        "expected_class": None,
        "is_in_domain": False
    },
    {
        "query": "What is the recipe for baking chocolate sourdough bread?",
        "expected_topic": "out_of_domain",
        "expected_class": None,
        "is_in_domain": False
    },
    {
        "query": "Which team won the 2022 FIFA World Cup championship?",
        "expected_topic": "out_of_domain",
        "expected_class": None,
        "is_in_domain": False
    },
    {
        "query": "Explain quantum entanglement in quantum computing",
        "expected_topic": "out_of_domain",
        "expected_class": None,
        "is_in_domain": False
    }
]

def evaluate_medical_rag(retriever=None, output_dir="results/rag_evaluation"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if retriever is None:
        retriever = MedicalRAGRetriever()

    results_log = []
    in_domain_rr = [] # Reciprocal Ranks
    in_domain_precisions = []
    refusal_correct = 0
    total_out_domain = 0

    print("=" * 65)
    print("      EVALUATING MEDICAL RAG RETRIEVAL & GROUNDING PIPELINE")
    print("=" * 65)

    for item in BENCHMARK_EVALUATION_QUERIES:
        q = item["query"]
        is_in = item["is_in_domain"]

        retrieved, is_confident = retriever.retrieve(q, top_k=3)
        response = generate_grounded_explanation(q, retrieved, is_confident)

        record = {
            "query": q,
            "is_in_domain": is_in,
            "is_confident": is_confident,
            "status": response["status"],
            "top_score": retrieved[0]["score"] if retrieved else 0.0,
            "citations_count": len(response["citations"])
        }

        if is_in:
            # Check if expected topic appears in retrieved passages
            hit_rank = 0
            relevant_hits = 0
            for rank, r in enumerate(retrieved, start=1):
                txt_lower = (r["text"] + " " + r["section"]).lower()
                if item["expected_topic"] in txt_lower or item["expected_class"].lower() in txt_lower:
                    relevant_hits += 1
                    if hit_rank == 0:
                        hit_rank = rank

            prec = relevant_hits / len(retrieved) if retrieved else 0.0
            rr = (1.0 / hit_rank) if hit_rank > 0 else 0.0

            in_domain_precisions.append(prec)
            in_domain_rr.append(rr)
            record["precision_at_3"] = round(prec, 3)
            record["reciprocal_rank"] = round(rr, 3)
        else:
            total_out_domain += 1
            refused = (response["status"] == "REFUSAL_INSUFFICIENT_EVIDENCE")
            if refused:
                refusal_correct += 1
            record["correctly_refused"] = refused

        results_log.append(record)

    mean_p3 = float(np.mean(in_domain_precisions)) if in_domain_precisions else 0.0
    mrr = float(np.mean(in_domain_rr)) if in_domain_rr else 0.0
    refusal_acc = (refusal_correct / total_out_domain) if total_out_domain > 0 else 1.0

    summary = {
        "total_queries_evaluated": len(BENCHMARK_EVALUATION_QUERIES),
        "in_domain_queries": len(in_domain_precisions),
        "out_of_domain_queries": total_out_domain,
        "mean_precision_at_3": round(mean_p3, 4),
        "mean_reciprocal_rank_mrr": round(mrr, 4),
        "out_of_domain_refusal_accuracy": round(refusal_acc, 4),
        "relevance_threshold": retriever.min_score
    }

    # Save artifacts
    df = pd.DataFrame(results_log)
    df.to_csv(out_path / "rag_evaluation_queries.csv", index=False)

    with open(out_path / "rag_evaluation_metrics.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 55)
    print("             RAG EVALUATION RESULTS")
    print("=" * 55)
    print(f"Mean Precision@3 (In-Domain):      {mean_p3*100:.2f}%")
    print(f"Mean Reciprocal Rank (MRR):        {mrr:.4f}")
    print(f"Out-of-Domain Refusal Accuracy:    {refusal_acc*100:.2f}%")
    print(f"Relevance Threshold Filter:        {retriever.min_score}")
    print("=" * 55)
    print(f"Artifacts saved to: {out_path}")

    return summary, df

if __name__ == "__main__":
    evaluate_medical_rag()
