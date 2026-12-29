"""
Federated Learning Training and Evaluation Engine.
Supports:
1. Standard FedAvg (IID)
2. Standard FedAvg (Non-IID Dirichlet alpha=0.5)
3. Proposed Fed-CWA (Non-IID Dirichlet alpha=0.5)

Executes multiple communication rounds with:
- Simulated client local training
- Sample-weighted or Diversity-weighted aggregation
- Global server validation monitoring after each round
- Validation-only best model checkpointing
- Final evaluation on untouched held-out test set
"""

import copy
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import matplotlib.pyplot as plt

from ..models import get_model
from ..dataset import load_ecg_splits, ECGDataset, CLASS_NAMES
from ..metrics import compute_all_metrics, plot_confusion_matrix, plot_roc_curves
from .partition import (
    create_iid_partitions,
    create_non_iid_dirichlet_partitions,
    summarize_partitions,
    save_partition_manifest
)
from .fed_avg import aggregate_fed_avg
from .imbalance_fl import aggregate_fed_cwa, get_client_smooth_class_weights

class FederatedExperimentRunner:
    def __init__(
        self,
        strategy="fed_avg", # "fed_avg" or "fed_cwa"
        partition_type="non_iid", # "iid" or "non_iid"
        num_clients=5,
        rounds=10,
        local_epochs=2,
        batch_size=32,
        local_lr=1e-3,
        dirichlet_alpha=0.5,
        dataset_dir="dataset",
        output_dir="results/federated",
        seed=42,
        device=None
    ):
        self.strategy = strategy
        self.partition_type = partition_type
        self.num_clients = num_clients
        self.rounds = rounds
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.local_lr = local_lr
        self.dirichlet_alpha = dirichlet_alpha
        self.dataset_dir = Path(dataset_dir)
        self.exp_name = f"{strategy}_{partition_type}"
        self.output_dir = Path(output_dir) / self.exp_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed

        # Seed determinism
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(self):
        print("=" * 70)
        print(f"   STARTING FEDERATED EXPERIMENT: {self.exp_name.upper()}")
        print("=" * 70)
        print(f"Strategy:         {self.strategy}")
        print(f"Partition Type:   {self.partition_type} (Alpha={self.dirichlet_alpha if self.partition_type=='non_iid' else 'N/A'})")
        print(f"Simulated Nodes:  {self.num_clients} client sites")
        print(f"Communication:    {self.rounds} rounds | Local Epochs: {self.local_epochs}")
        print(f"Device:           {self.device} | Seed: {self.seed}")

        # 1. Load Data Splits (Server keeps val and test centralized)
        splits = load_ecg_splits(self.dataset_dir)
        X_train, y_train = splits["X_train"], splits["y_train"]
        X_val, y_val = splits["X_val"], splits["y_val"]
        X_test, y_test = splits["X_test"], splits["y_test"]

        val_loader = DataLoader(ECGDataset(X_val, y_val), batch_size=64, shuffle=False)
        test_loader = DataLoader(ECGDataset(X_test, y_test), batch_size=64, shuffle=False)

        # 2. Partition Training Data
        if self.partition_type == "iid":
            client_indices = create_iid_partitions(y_train, num_clients=self.num_clients, seed=self.seed)
        else:
            client_indices = create_non_iid_dirichlet_partitions(
                y_train, num_clients=self.num_clients, alpha=self.dirichlet_alpha, seed=self.seed
            )

        summary_df = summarize_partitions(client_indices, y_train)
        save_partition_manifest(client_indices, summary_df, self.output_dir, partition_name=self.partition_type)
        print("\nClient Label Distribution Summary:")
        print(summary_df.to_string(index=False))

        # Build client data loaders and precompute distributions
        client_loaders = {}
        client_sample_counts = {}
        client_class_distributions = {}
        client_loss_weights = {}

        for k in range(self.num_clients):
            k_indices = client_indices[k]
            k_x = X_train[k_indices]
            k_y = y_train[k_indices]
            client_sample_counts[k] = len(k_indices)
            client_class_distributions[k] = np.bincount(k_y, minlength=5).tolist()

            client_loaders[k] = DataLoader(ECGDataset(k_x, k_y), batch_size=self.batch_size, shuffle=True)

            if self.strategy == "fed_cwa":
                client_loss_weights[k] = get_client_smooth_class_weights(k_y, num_classes=5).to(self.device)
            else:
                client_loss_weights[k] = None

        # 3. Initialize Global Model at Server
        global_model = get_model("ECG_CNN_V3", in_channels=12, num_classes=5).to(self.device)

        best_val_f1 = -1.0
        best_round = 0
        best_model_path = self.output_dir / "best_global_model.pth"

        history = {
            "round": [],
            "mean_client_loss": [],
            "val_loss": [],
            "val_acc": [],
            "val_macro_f1": []
        }

        start_time = time.time()

        # 4. Communication Rounds Loop
        for rnd in range(1, self.rounds + 1):
            client_states = []
            client_losses = []

            # Client Local Training
            for k in range(self.num_clients):
                local_model = copy.deepcopy(global_model)
                local_model.train()

                if client_loss_weights[k] is not None:
                    criterion = nn.CrossEntropyLoss(weight=client_loss_weights[k], label_smoothing=0.02)
                else:
                    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)

                optimizer = AdamW(local_model.parameters(), lr=self.local_lr, weight_decay=1e-3)

                local_loss_sum = 0.0
                local_batches = 0

                for _ in range(self.local_epochs):
                    for signals, labels in client_loaders[k]:
                        signals, labels = signals.to(self.device), labels.to(self.device)
                        optimizer.zero_grad()
                        outputs = local_model(signals)
                        loss = criterion(outputs, labels)
                        loss.backward()
                        nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=1.0)
                        optimizer.step()

                        local_loss_sum += loss.item()
                        local_batches += 1

                client_losses.append(local_loss_sum / max(local_batches, 1))
                client_states.append(local_model.state_dict())

            mean_train_loss = float(np.mean(client_losses))

            # Aggregation at Server
            if self.strategy == "fed_cwa":
                global_state, agg_weights = aggregate_fed_cwa(
                    client_states, client_sample_counts, client_class_distributions, num_classes=5, lambda_div=0.5
                )
            else:
                global_state = aggregate_fed_avg(client_states, client_sample_counts)

            global_model.load_state_dict(global_state)

            # Global Validation at Server
            global_model.eval()
            val_loss = 0.0
            val_preds = []
            val_targets = []
            val_probs = []
            val_criterion = nn.CrossEntropyLoss()

            with torch.no_grad():
                for signals, labels in val_loader:
                    signals, labels = signals.to(self.device), labels.to(self.device)
                    outputs = global_model(signals)
                    loss = val_criterion(outputs, labels)
                    val_loss += loss.item() * signals.size(0)

                    probs = torch.softmax(outputs, dim=1)
                    val_probs.extend(probs.cpu().numpy())
                    val_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
                    val_targets.extend(labels.cpu().numpy())

            val_loss = val_loss / len(val_targets)
            val_metrics = compute_all_metrics(val_targets, val_preds, val_probs)
            val_acc = val_metrics["accuracy"] * 100.0
            val_f1 = val_metrics["macro_f1"] * 100.0

            history["round"].append(rnd)
            history["mean_client_loss"].append(mean_train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_macro_f1"].append(val_f1)

            print(
                f"Round {rnd:02d}/{self.rounds:02d} | "
                f"Mean Client Loss: {mean_train_loss:.4f} | "
                f"Global Val Loss: {val_loss:.4f} | "
                f"Global Val Acc: {val_acc:5.2f}% | "
                f"Global Val Macro-F1: {val_f1:5.2f}%"
            )

            # Checkpoint best global model based on validation metrics only
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_round = rnd
                torch.save({
                    "round": rnd,
                    "model_state_dict": global_model.state_dict(),
                    "val_macro_f1": val_f1,
                    "val_acc": val_acc,
                    "strategy": self.strategy,
                    "partition_type": self.partition_type
                }, best_model_path)
                print(f"  --> Saved new best global model at round {rnd} (Val F1: {val_f1:.2f}%)")

        total_time = time.time() - start_time
        print(f"\nFederated training completed in {total_time:.1f}s. Best Round: {best_round} (Val F1: {best_val_f1:.2f}%)")

        # 5. Evaluate Best Global Model on Untouched Held-Out Test Set
        print("\n" + "=" * 70)
        print(f"   FINAL HELD-OUT TEST EVALUATION FOR {self.exp_name.upper()}")
        print("=" * 70)
        checkpoint = torch.load(best_model_path, map_location=self.device)
        global_model.load_state_dict(checkpoint["model_state_dict"])
        global_model.eval()

        test_preds = []
        test_targets = []
        test_probs = []

        with torch.no_grad():
            for signals, labels in test_loader:
                signals = signals.to(self.device)
                outputs = global_model(signals)
                probs = torch.softmax(outputs, dim=1)
                test_probs.extend(probs.cpu().numpy())
                test_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
                test_targets.extend(labels.numpy())

        test_metrics = compute_all_metrics(test_targets, test_preds, test_probs)
        test_metrics["experiment_name"] = self.exp_name
        test_metrics["strategy"] = self.strategy
        test_metrics["partition_type"] = self.partition_type
        test_metrics["best_round"] = best_round
        test_metrics["training_time_seconds"] = total_time

        print(f"Test Accuracy:        {test_metrics['accuracy']*100:.2f}%")
        print(f"Test Macro Precision: {test_metrics['macro_precision']*100:.2f}%")
        print(f"Test Macro Recall:    {test_metrics['macro_recall']*100:.2f}%")
        print(f"Test Macro F1-Score:  {test_metrics['macro_f1']*100:.2f}%")
        print(f"Test Weighted F1:     {test_metrics['weighted_f1']*100:.2f}%")
        if test_metrics["roc_auc_macro"] is not None:
            print(f"Test Macro ROC-AUC:   {test_metrics['roc_auc_macro']:.4f}")

        # 6. Save Artifacts
        metrics_path = self.output_dir / "test_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(test_metrics, f, indent=4)

        history_df = pd.DataFrame(history)
        history_csv = self.output_dir / "federated_history.csv"
        history_df.to_csv(history_csv, index=False)

        # Plot curves
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        rnds = history["round"]
        ax1.plot(rnds, history["mean_client_loss"], label="Mean Client Loss", color="#d32f2f", marker="o")
        ax1.plot(rnds, history["val_loss"], label="Global Val Loss", color="#1976d2", linestyle="--")
        ax1.set_xlabel("Communication Round")
        ax1.set_ylabel("Loss")
        ax1.set_title(f"{self.exp_name} - Loss per Round")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(rnds, history["val_acc"], label="Val Accuracy (%)", color="#388e3c", marker="s")
        ax2.plot(rnds, history["val_macro_f1"], label="Val Macro-F1 (%)", color="#f57c00", marker="^")
        ax2.set_xlabel("Communication Round")
        ax2.set_ylabel("Score (%)")
        ax2.set_title(f"{self.exp_name} - Global Validation Scores")
        ax2.legend()
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        plt.savefig(self.output_dir / "round_history.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Plot Confusion Matrix
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            save_path=self.output_dir / "test_confusion_matrix.png",
            title=f"Confusion Matrix - {self.exp_name}"
        )

        return test_metrics, history

def run_federated_benchmark_suite(dataset_dir="dataset", output_base="results/federated_suite", rounds=8, seed=42):
    """
    Executes the complete experimental comparison required by Rules 5 & 6:
    1. Standard FedAvg (IID)
    2. Standard FedAvg (Non-IID)
    3. Imbalance-Aware Fed-CWA (Non-IID)
    """
    suite_dir = Path(output_base)
    suite_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        {"strategy": "fed_avg", "partition_type": "iid", "desc": "Standard FedAvg (IID)"},
        {"strategy": "fed_avg", "partition_type": "non_iid", "desc": "Standard FedAvg (Non-IID Dir-0.5)"},
        {"strategy": "fed_cwa", "partition_type": "non_iid", "desc": "Proposed Fed-CWA (Non-IID Dir-0.5)"}
    ]

    all_results = []
    print("\n" + "=" * 75)
    print("      RUNNING COMPLETE FEDERATED LEARNING BENCHMARK SUITE")
    print("=" * 75)

    for cfg in configs:
        runner = FederatedExperimentRunner(
            strategy=cfg["strategy"],
            partition_type=cfg["partition_type"],
            num_clients=5,
            rounds=rounds,
            local_epochs=2,
            batch_size=32,
            local_lr=1e-3,
            dirichlet_alpha=0.5,
            dataset_dir=dataset_dir,
            output_dir=suite_dir,
            seed=seed
        )
        metrics, _ = runner.run()

        row = {
            "Configuration": cfg["desc"],
            "Strategy": cfg["strategy"].upper(),
            "Partition": cfg["partition_type"].upper(),
            "Test Accuracy (%)": round(metrics["accuracy"] * 100.0, 2),
            "Test Macro-F1 (%)": round(metrics["macro_f1"] * 100.0, 2),
            "Test Weighted-F1 (%)": round(metrics["weighted_f1"] * 100.0, 2),
            "Macro ROC-AUC": round(metrics["roc_auc_macro"], 4) if metrics["roc_auc_macro"] else "N/A",
            "Best Round": metrics["best_round"],
            "Training Time (s)": round(metrics["training_time_seconds"], 1)
        }
        all_results.append(row)

    # Save suite summary
    df = pd.DataFrame(all_results)
    summary_path = suite_dir / "federated_benchmark_summary.csv"
    df.to_csv(summary_path, index=False)

    json_path = suite_dir / "federated_benchmark_summary.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4)

    print("\n" + "=" * 75)
    print("            FEDERATED BENCHMARK SUITE SUMMARY TABLE")
    print("=" * 75)
    print(df.to_string(index=False))
    print("=" * 75)

    return df

if __name__ == "__main__":
    run_federated_benchmark_suite(rounds=8, seed=42)
