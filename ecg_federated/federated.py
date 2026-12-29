"""Federated learning utilities for the ECG package."""

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

from src.federated.train_fl import FederatedExperimentRunner
from src.federated.fed_avg import aggregate_fed_avg


class FederatedClient:
    def __init__(self, client_id, train_loader, model_fn):
        self.client_id = client_id
        self.train_loader = train_loader
        self.model = model_fn()
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.state_dict = None

    def train(self, epochs=1):
        self.model.train()
        optimizer = AdamW(self.model.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss()

        for _ in range(epochs):
            for inputs, labels in self.train_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).long()

                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        self.state_dict = {
            key: value.detach().cpu().clone()
            for key, value in self.model.state_dict().items()
        }
        return self.state_dict


def create_federated_client(client_id, train_loader, model_fn):
    return FederatedClient(client_id, train_loader, model_fn)


def aggregate_client_updates(client_updates):
    if not client_updates:
        raise ValueError("No client updates to aggregate.")

    return aggregate_fed_avg(
        client_updates,
        [1] * len(client_updates),
    )


def train_fl(*args, **kwargs):
    """Run the existing federated training experiment."""
    return FederatedExperimentRunner(*args, **kwargs).run()


__all__ = [
    "FederatedClient",
    "create_federated_client",
    "aggregate_client_updates",
    "aggregate_fed_avg",
    "train_fl",
]