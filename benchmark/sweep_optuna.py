import pathlib
import sys
import json
import optuna

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.federated.train_fl import FederatedExperimentRunner
from benchmark import utils


def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    local_epochs = trial.suggest_int("local_epochs", 1, 5)
    num_clients = trial.suggest_int("num_clients", 2, 5)

    runner = FederatedExperimentRunner(
        strategy="fed_avg",
        partition_type="iid",
        num_clients=num_clients,
        rounds=8,
        local_epochs=local_epochs,
        batch_size=32,
        local_lr=lr,
        dirichlet_alpha=0.5,
        dataset_dir=str(PROJECT_ROOT / "dataset"),
        output_dir=str(
            PROJECT_ROOT / "benchmark" / "outputs" / f"sweep_{trial.number}"
        ),
        seed=42,
    )

    test_metrics, history = runner.run()

    # Select hyperparameters using validation Macro-F1, not test Macro-F1.
    best_val_f1 = max(history["val_macro_f1"]) / 100.0
    print(f"Trial {trial.number}: best validation Macro-F1 = {best_val_f1:.4f}")

    return best_val_f1


def main():
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)

    summary_path = utils.output_path("optuna_study_summary", ".json")
    summary_path.write_text(
        json.dumps(
            {
                "optimization_metric": "best_validation_macro_f1",
                "dataset": "synthetic dataset",
                "best_params": study.best_params,
                "best_value": study.best_value,
                "trials": [
                    {
                        "number": t.number,
                        "params": t.params,
                        "value": t.value,
                        "state": t.state.name,
                    }
                    for t in study.trials
                ],
            },
            indent=4,
        ),
        encoding="utf-8",
    )
    print(f"Optuna study summary saved to {summary_path}")


if __name__ == "__main__":
    main()
