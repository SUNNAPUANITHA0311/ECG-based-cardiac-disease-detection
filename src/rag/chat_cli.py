"""
Interactive CLI for Source-Grounded Medical RAG Assistant.
Provides conversational clinical inquiry with traceable citations and out-of-domain refusal.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.rag.retriever import MedicalRAGRetriever
from src.rag.grounded_explainer import generate_grounded_explanation


def run_interactive_cli():
    print("=" * 70)
    print("   SOURCE-GROUNDED CLINICAL ECG & CARDIOLOGY ASSISTANT (RAG)")
    print("   Indexed: AHA/ACCF/HRS ECG Guidelines & ESC ACS Guidelines")
    print("=" * 70)
    print("\nInitializing clinical knowledge base and semantic index...")

    try:
        retriever = MedicalRAGRetriever()
    except Exception as e:
        print(f"Error initializing retriever: {e}")
        return

    print(f"\nKnowledge base active with {len(retriever.chunks)} verified clinical passages.")
    print("Type your clinical cardiology questions (or 'exit' to quit).\n")
    print("Sample Questions:")
    print("  1. What are the ESC J-point cutoffs for acute STEMI?")
    print("  2. What are the diagnostic criteria for Left Bundle Branch Block?")
    print("  3. What are the Sokolow-Lyon criteria for Left Ventricular Hypertrophy?")
    print("  4. How to bake sourdough bread? (Tests out-of-domain refusal)\n")

    while True:
        try:
            query = input("\n[Clinical Query] > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break

        if not query:
            continue

        if query.lower() in ["exit", "quit", "bye", "q"]:
            print("Exiting clinical assistant. Goodbye!")
            break

        print("\nSearching clinical guidelines & analyzing evidence...")
        results, is_confident = retriever.retrieve(query, top_k=3)
        response = generate_grounded_explanation(query, results, is_confident)

        print("-" * 70)
        print(f"Status: {response['status']}")
        print("-" * 70)
        print(response["explanation"])

        if response["status"] == "SUCCESS_GROUNDED" and response["citations"]:
            print("\n" + "=" * 30 + " CITATION TRACEABILITY " + "=" * 30)
            for cit in response["citations"]:
                print(f"[{cit['reference_index']}] {cit['document']}")
                print(f"    Section:   {cit['section']}")
                print(f"    Citation:  {cit['citation']}")
                print(f"    Relevance: {cit['relevance_score']:.4f}\n")


if __name__ == "__main__":
    run_interactive_cli()

