# Federated learning server using Flower
import os
import numpy as np
import torch
from flwr import server
from flwr.server.strategy import FedAvg
from federated.model import ECG_CNN_V3


def get_initial_parameters():
    """Return model parameters as a list of NumPy arrays.
    Flower expects a list of ndarrays, each corresponding to a weight tensor.
    """
    model = ECG_CNN_V3()
    return [val.cpu().numpy() for val in model.state_dict().values()]


def fit_config(rnd: int):
    """Configuration for each training round – can be extended.
    """
    return {"rnd": rnd}


def evaluate_config(rnd: int):
    return {"rnd": rnd}


def main():
    # Server configuration
    num_rounds = int(os.getenv("FLWR_NUM_ROUNDS", "5"))
    strategy = FedAvg(
        fraction_fit=1.0,  # use all available clients each round
        fraction_eval=0.0,  # no evaluation on server side for simplicity
        min_fit_clients=1,
        min_eval_clients=0,
        min_available_clients=1,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=evaluate_config,
        initial_parameters=server.FedAvgParams(initial_parameters=get_initial_parameters())
    )
    # Start the server – default address localhost:8080
    server_address = os.getenv("FLWR_SERVER_ADDRESS", "0.0.0.0:8080")
    print(f"[Server] Starting Flower server at {server_address} for {num_rounds} rounds")
    server.start_server(server_address=server_address, config={"num_rounds": num_rounds}, strategy=strategy)

if __name__ == "__main__":
    main()
