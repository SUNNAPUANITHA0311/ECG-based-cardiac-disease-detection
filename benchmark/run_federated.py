# run_federated.py â€“ Wrapper that executes the full federated benchmark suite
"""Executes the federated learning benchmark suite defined in ``src.federated.train_fl``.

The suite runs three configurations (FedAvg IID, FedAvg Nonâ€‘IID, Fedâ€‘CWA Nonâ€‘IID)
and stores all artefacts under ``benchmark/outputs/federated_suite`` with
timestamped filenames.
"""
import pathlib
import sys

# Add the project root to the import search path so that ``src`` can be imported.
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.federated.train_fl import run_federated_benchmark_suite

def main():
    # Directory containing the raw ECG data (adjust if your dataset lives elsewhere)
    dataset_dir = str(PROJECT_ROOT / "dataset")
    # Output base for the federated suite â€“ all files will live under this folder.
    output_base = str(pathlib.Path(__file__).parent / "outputs" / "federated_suite")
    # Run the benchmark (8 communication rounds, deterministic seed)
    run_federated_benchmark_suite(
        dataset_dir=dataset_dir,
        output_base=output_base,
        rounds=8,
        seed=42,
    )

if __name__ == "__main__":
    main()

