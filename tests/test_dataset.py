import numpy as np
import pytest
import torch
from ecg_federated.dataset import ECGDataset, get_dataloaders, compute_class_weights, CLASS_NAMES

# Helper to create a tiny synthetic dataset
def make_fake_data(num_samples=10):
    # shape (N, 1000, 12)
    X = np.random.randn(num_samples, 1000, 12).astype(np.float32)
    y = np.random.randint(0, len(CLASS_NAMES), size=num_samples)
    return X, y

def test_ecg_dataset_len_and_getitem():
    X, y = make_fake_data(5)
    ds = ECGDataset(X, y)
    assert len(ds) == 5
    sig, lbl = ds[0]
    # Tensor shapes: (12, 1000) and scalar label
    assert sig.shape == (12, 1000)
    assert lbl.shape == ()

def test_compute_class_weights_balanced():
    # 4 samples, 2 per class (assuming 5 classes, some zero counts)
    y = np.array([0, 0, 1, 1])
    weights = compute_class_weights(y, num_classes=5)
    # Classes with zero count should get weight = total/(num_classes*1) because we max(count,1)
    total = len(y)
    expected = total / (5 * np.maximum(np.bincount(y, minlength=5), 1))
    np.testing.assert_allclose(weights.numpy(), expected)

def test_dataloaders_reproducibility():
    X, y = make_fake_data(20)
    # Save synthetic files to temporary dir
    import tempfile, pathlib, os
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        np.save(td_path / "X_train.npy", X)
        np.save(td_path / "y_train.npy", y)
        np.save(td_path / "X_val.npy", X)
        np.save(td_path / "y_val.npy", y)
        np.save(td_path / "X_test.npy", X)
        np.save(td_path / "y_test.npy", y)
        train_loader, val_loader, test_loader, splits = get_dataloaders(
            dataset_dir=str(td_path), batch_size=4, augment_train=False, seed=123
        )
        # Ensure deterministic ordering across two loaders with same seed
        first_batch = next(iter(train_loader))[0].clone()
        # Recreate loader with same seed
        train_loader2, _, _, _ = get_dataloaders(
            dataset_dir=str(td_path), batch_size=4, augment_train=False, seed=123
        )
        second_batch = next(iter(train_loader2))[0]
        assert torch.allclose(first_batch, second_batch)
