"""
Federated Averaging (FedAvg) Aggregation Engine.
Implements McMahan et al. (2017) sample-count-weighted parameter averaging:
w_{t+1} = sum_{k=1}^K (n_k / N) * w_{t+1}^k
where n_k is client k's local training sample count, and N = sum_k n_k.
"""

import copy
import torch

def aggregate_fed_avg(client_models, client_sample_counts):
    """
    Aggregates a list of client state dicts using standard FedAvg.
    Args:
        client_models: list of PyTorch model state dicts (or models)
        client_sample_counts: list or dict of sample counts per client
    Returns:
        global_state_dict: aggregated parameters
    """
    num_clients = len(client_models)
    assert num_clients > 0, "No client models to aggregate."

    # Convert counts to list if dict
    if isinstance(client_sample_counts, dict):
        counts = [client_sample_counts[k] for k in range(num_clients)]
    else:
        counts = list(client_sample_counts)

    total_samples = sum(counts)
    assert total_samples > 0, "Total sample count must be positive."

    # Calculate client weights alpha_k = n_k / N
    client_weights = [c / total_samples for c in counts]

    # Get state dicts
    state_dicts = []
    for m in client_models:
        if hasattr(m, "state_dict"):
            state_dicts.append(m.state_dict())
        else:
            state_dicts.append(m)

    # Initialize aggregated state dict with zeros of the same shape and type
    global_state_dict = copy.deepcopy(state_dicts[0])
    for key in global_state_dict.keys():
        # Handle floating point weights
        if global_state_dict[key].is_floating_point():
            global_state_dict[key] = torch.zeros_like(global_state_dict[key])
            for k in range(num_clients):
                global_state_dict[key] += client_weights[k] * state_dicts[k][key]
        else:
            # For non-floating point buffers (e.g. num_batches_tracked in BatchNorm)
            # take the most common or client 0
            global_state_dict[key] = state_dicts[0][key]

    return global_state_dict
