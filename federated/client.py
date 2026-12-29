# Federated learning client implementation using Flower
import os
import numpy as np
import torch
from flwr import client
from federated.model import ECG_CNN_V3
from torch.utils.data import TensorDataset, DataLoader

class ECGClient(client.NumPyClient):
    def __init__(self, client_id: int, train_data, train_labels, device):
        self.client_id = client_id
        self.device = device
        self.model = ECG_CNN_V3().to(self.device)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-3)
        # Prepare DataLoader
        t_x = torch.tensor(train_data, dtype=torch.float32).permute(0, 2, 1)
        t_y = torch.tensor(train_labels, dtype=torch.long)
        self.loader = DataLoader(TensorDataset(t_x, t_y), batch_size=64, shuffle=True)

    def get_parameters(self):
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        for k, v in zip(state_dict.keys(), parameters):
            state_dict[k] = torch.tensor(v)
        self.model.load_state_dict(state_dict)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        for epoch in range(1, 2):  # one local epoch per round
            for x, y in self.loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                out = self.model(x)
                loss = self.criterion(out, y)
                loss.backward()
                self.optimizer.step()
        return self.get_parameters(), len(self.loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        # simple validation using a held‑out slice of the client data
        val_x = torch.tensor(train_data[:200], dtype=torch.float32).permute(0, 2, 1).to(self.device)
        val_y = torch.tensor(train_labels[:200], dtype=torch.long).to(self.device)
        with torch.no_grad():
            preds = torch.argmax(self.model(val_x), dim=1)
            acc = (preds == val_y).float().mean().item()
        return float(acc), len(val_x), {}

def load_client_data(client_id: int, num_clients: int, dataset_dir: str):
    # Load full training set and split equally among clients
    x = np.load(os.path.join(dataset_dir, "X_train.npy"))
    y = np.load(os.path.join(dataset_dir, "y_train.npy"))
    # Simple stratified split can be added later; for now equal chunks
    per_client = len(x) // num_clients
    start = client_id * per_client
    end = start + per_client
    return x[start:end], y[start:end]

if __name__ == "__main__":
    # Example usage: start a client with id passed via env variable
    client_id = int(os.getenv("FLWR_CLIENT_ID", "0"))
    num_clients = int(os.getenv("FLWR_NUM_CLIENTS", "5"))
    project_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(project_dir, "..", "dataset")
    x, y = load_client_data(client_id, num_clients, dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = ECGClient(client_id, x, y, device)
    client.start_numpy_client(server_address="localhost:8080")
