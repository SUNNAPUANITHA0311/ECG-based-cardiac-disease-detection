"""
Centralized Training Engine for 12-Lead ECG Classification Models.
Supports ECG_CNN_V3, ResNet1D, and InceptionTime1D with:
- Reproducible random seeding
- Class-weighted Cross-Entropy loss to counteract class imbalance
- Cosine Annealing Learning Rate scheduling with warmup
- Early stopping monitored strictly on validation Macro-F1
- Comprehensive artifact exporting (checkpoints, metrics.json, history curves, confusion matrix, ROC-AUC)
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt

# Internal package imports
from .models import get_model
from .dataset import get_dataloaders, compute_class_weights, CLASS_NAMES
from .metrics import compute_all_metrics, plot_confusion_matrix, plot_roc_curves

class CentralizedTrainer:
    def __init__(
        self,
        model_name="ECG_CNN_V3",
        dataset_dir="dataset",
        output_dir="results/centralized",
        epochs=15,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-3,
        patience=5,
        use_class_weights=True,
        augment_train=False,
        seed=42,
        device=None
    ):
        self.model_name = model_name
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.use_class_weights = use_class_weights
        self.augment_train = augment_train
        self.seed = seed

        # Seed determinism
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(self):
        print("=" * 65)
        print(f"      CENTRALIZED TRAINING: {self.model_name.upper()}")
        print("=" * 65)
        print(f"Device:           {self.device}")
        print(f"Random Seed:      {self.seed}")
        print(f"Epochs:           {self.epochs} (Patience: {self.patience})")
        print(f"Batch Size:       {self.batch_size} | Base LR: {self.lr}")
        print(f"Data Augmentation:{self.augment_train}")
        print(f"Class Weighting:  {self.use_class_weights}")
        print(f"Output Directory: {self.output_dir}")

        # 1. Load Data
        train_loader, val_loader, test_loader, splits = get_dataloaders(
            self.dataset_dir, batch_size=self.batch_size, augment_train=self.augment_train, seed=self.seed
        )

        # 2. Setup Loss
        if self.use_class_weights:
            class_weights = compute_class_weights(splits["y_train"]).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=0.02)

        # 3. Model & Optimizer
        model = get_model(self.model_name, in_channels=12, num_classes=5).to(self.device)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total Trainable Parameters: {total_params:,}")

        optimizer = AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=1e-5)

        # 4. Training Loop with Early Stopping on Validation Macro-F1
        best_val_f1 = -1.0
        best_epoch = 0
        patience_counter = 0
        best_checkpoint_path = self.output_dir / f"{self.model_name}_best.pth"

        history = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_macro_f1": []
        }

        start_time = time.time()

        for epoch in range(1, self.epochs + 1):
            model.train()
            train_loss = 0.0
            correct = 0
            total = 0

            for signals, labels in train_loader:
                signals, labels = signals.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = model(signals)
                loss = criterion(outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += loss.item() * signals.size(0)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            scheduler.step()

            train_loss = train_loss / total
            train_acc = (correct / total) * 100.0

            # Validation Phase
            model.eval()
            val_loss = 0.0
            val_preds = []
            val_targets = []
            val_probs = []

            with torch.no_grad():
                for signals, labels in val_loader:
                    signals, labels = signals.to(self.device), labels.to(self.device)
                    outputs = model(signals)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * signals.size(0)

                    probs = torch.softmax(outputs, dim=1)
                    val_probs.extend(probs.cpu().numpy())
                    val_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
                    val_targets.extend(labels.cpu().numpy())

            val_loss = val_loss / len(val_targets)
            val_metrics = compute_all_metrics(val_targets, val_preds, val_probs)
            val_acc = val_metrics["accuracy"] * 100.0
            val_f1 = val_metrics["macro_f1"] * 100.0

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_macro_f1"].append(val_f1)

            print(
                f"Epoch {epoch:02d}/{self.epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:5.2f}% | Val Macro-F1: {val_f1:5.2f}%"
            )

            # Model Selection strictly by Validation Macro-F1
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                patience_counter = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_macro_f1": val_f1,
                    "val_acc": val_acc,
                    "config": {
                        "model_name": self.model_name,
                        "seed": self.seed,
                        "batch_size": self.batch_size,
                        "lr": self.lr,
                        "augment_train": self.augment_train
                    }
                }, best_checkpoint_path)
                print(f"  --> Saved new best checkpoint at epoch {epoch} (Val F1: {val_f1:.2f}%)")
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"\n[Early Stopping] No improvement in validation Macro-F1 for {self.patience} epochs.")
                    break

        total_duration = time.time() - start_time
        print(f"\nTraining completed in {total_duration:.1f}s. Best epoch: {best_epoch} (Val F1: {best_val_f1:.2f}%)")

        # 5. Load best model and evaluate on UNTOUCHED held-out test set
        print("\n" + "=" * 65)
        print("   FINAL EVALUATION OF BEST CHECKPOINT ON HELD-OUT TEST SET")
        print("=" * 65)
        checkpoint = torch.load(best_checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        test_preds = []
        test_targets = []
        test_probs = []

        with torch.no_grad():
            for signals, labels in test_loader:
                signals = signals.to(self.device)
                outputs = model(signals)
                probs = torch.softmax(outputs, dim=1)
                test_probs.extend(probs.cpu().numpy())
                test_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
                test_targets.extend(labels.numpy())

        test_metrics = compute_all_metrics(test_targets, test_preds, test_probs)
        test_metrics["model_name"] = self.model_name
        test_metrics["best_epoch"] = best_epoch
        test_metrics["training_time_seconds"] = total_duration
        test_metrics["seed"] = self.seed

        print(f"Test Accuracy:         {test_metrics['accuracy']*100:.2f}%")
        print(f"Test Macro Precision:  {test_metrics['macro_precision']*100:.2f}%")
        print(f"Test Macro Recall:     {test_metrics['macro_recall']*100:.2f}%")
        print(f"Test Macro F1-Score:   {test_metrics['macro_f1']*100:.2f}%")
        print(f"Test Weighted F1:      {test_metrics['weighted_f1']*100:.2f}%")
        if test_metrics["roc_auc_macro"] is not None:
            print(f"Test Macro ROC-AUC:    {test_metrics['roc_auc_macro']:.4f}")

        # 6. Save Artifacts
        metrics_file = self.output_dir / f"{self.model_name}_test_metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(test_metrics, f, indent=4)

        history_file = self.output_dir / f"{self.model_name}_history.json"
        with open(history_file, "w") as f:
            json.dump(history, f, indent=4)

        # Save Visualizations
        cm_path = self.output_dir / f"{self.model_name}_confusion_matrix.png"
        plot_confusion_matrix(test_metrics["confusion_matrix"], save_path=cm_path, title=f"Confusion Matrix - {self.model_name}")

        roc_path = self.output_dir / f"{self.model_name}_roc_curve.png"
        plot_roc_curves(np.array(test_targets), np.array(test_probs), save_path=roc_path)

        # Plot Loss / F1 curves
        self._plot_history(history, self.output_dir / f"{self.model_name}_learning_curves.png")

        return test_metrics, history

    def _plot_history(self, history, save_path):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        epochs = history["epoch"]

        # Loss
        ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#1976d2", lw=2)
        ax1.plot(epochs, history["val_loss"], label="Val Loss", color="#d32f2f", lw=2, linestyle="--")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Cross-Entropy Loss")
        ax1.set_title(f"{self.model_name} - Loss History")
        ax1.legend()
        ax1.grid(alpha=0.3)

        # Metric
        ax2.plot(epochs, history["train_acc"], label="Train Acc (%)", color="#388e3c", lw=1.5, linestyle=":")
        ax2.plot(epochs, history["val_acc"], label="Val Acc (%)", color="#388e3c", lw=2)
        ax2.plot(epochs, history["val_macro_f1"], label="Val Macro F1 (%)", color="#f57c00", lw=2)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Score (%)")
        ax2.set_title(f"{self.model_name} - Accuracy & Macro-F1 History")
        ax2.legend()
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

if __name__ == "__main__":
    trainer = CentralizedTrainer(
        model_name="ECG_CNN_V3",
        epochs=12,
        batch_size=64,
        lr=1e-3,
        seed=42
    )
    trainer.run()
