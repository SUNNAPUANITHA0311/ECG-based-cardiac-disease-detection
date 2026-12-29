import json
import numpy as np
import torch
import pytest
from ecg_federated.federated import create_federated_client, aggregate_client_updates
from ecg_federated.models import get_model
from ecg_federated.dataset import CLASS_NAMES

def test_federated_client_training_cycle():
    # Create a tiny synthetic dataset
    X = np.random.randn(8, 1000, 12).astype(np.float32)
    y = np.random.randint(0, len(CLASS_NAMES), size=8)
    # Write to temporary files
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        np.save(td_path / "X_train.npy", X)
        np.save(td_path / "y_train.npy", y)
        np.save(td_path / "X_val.npy", X)
        np.save(td_path / "y_val.npy", y)
        np.save(td_path / "X_test.npy", X)
        np.save(td_path / "y_test.npy", y)
        # Use get_dataloaders from the package to load them
        from ecg_federated.dataset import get_dataloaders
        train_loader, _, _, _ = get_dataloaders(dataset_dir=str(td_path), batch_size=4, augment_train=False, seed=0)
        # Initialize client with model
        client = create_federated_client(client_id=0, train_loader=train_loader, model_fn=lambda: get_model("ECG_CNN_V3", in_channels=12, num_classes=len(CLASS_NAMES)))
        # Perform one local training epoch
        client.train(epochs=1)
        # Ensure client has non‑null state_dict after training
        assert client.state_dict is not None

def test_aggregate_client_updates_simple():
    # Mock two client state dicts with simple tensors
    state1 = {"weight": torch.tensor([1.0, 2.0])}
    state2 = {"weight": torch.tensor([3.0, 4.0])}
    aggregated = aggregate_client_updates([state1, state2])
    # Expected average
    expected = torch.tensor([2.0, 3.0])
    assert torch.allclose(aggregated["weight"], expected)

