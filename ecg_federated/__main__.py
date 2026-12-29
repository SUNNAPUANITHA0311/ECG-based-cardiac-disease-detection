import pathlib, sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from benchmark.run_experiment import main as run_experiment  # noqa: E402

def main():
    """Entry point for the ``ecg-federated`` console script.
    Executes the full benchmark pipeline (data split, centralized
    training, federated training, Optuna sweep, evaluation, visualisation).
    """
    # The original batch script performed the same steps; we just call the
    # Python function that orchestrates them.
    run_experiment()

if __name__ == "__main__":
    main()
