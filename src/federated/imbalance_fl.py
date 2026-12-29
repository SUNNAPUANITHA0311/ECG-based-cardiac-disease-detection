"""
Defensible Research Contribution: Fed-CWA (Class-Weighted Aggregation & Frequency-Aware Local Objective).
Addresses the core limitation of standard FedAvg under non-IID class imbalance in medical ECG classification.

1. Local Objective:
   Smooth inverse class-frequency weighting prevents local model drift towards locally dominant pathologies:
   w_k(c) = ( n_k / (C * max(n_{k, c}, 1)) )^tau, with smoothing tau=0.35.

2. Global Aggregation (Fed-CWA):
   Instead of purely volume-based weighting (n_k / N), weights clients by Diagnostic Diversity-Adjusted Volume:
   tilde{n}_k = n_k * ( 1 + lambda * (H_k / log(C)) )
   where H_k is the Shannon entropy of client k's label distribution.
   gamma_k = tilde{n}_k / sum_j tilde{n}_j
   theta_{t+1} = sum_{k=1}^K gamma_k * theta_{t+1}^k
"""

import copy
import numpy as np
import torch
import torch.nn as nn

def compute_client_entropy_weights(client_sample_counts, client_class_distributions, num_classes=5, lambda_div=0.5):
    """
    Computes diagnostic diversity-adjusted aggregation weights gamma_k for each client.
    Args:
        client_sample_counts: dict or list of sample counts per client
        client_class_distributions: dict of {client_id: [count_c0, count_c1, ...]}
        num_classes: int
        lambda_div: float balancing sample volume vs diagnostic diversity
    Returns:
        weights: list of normalized aggregation weights summing to 1.0
    """
    num_clients = len(client_sample_counts)
    adjusted_counts = []
    max_entropy = np.log(num_classes) if num_classes > 1 else 1.0

    for k in range(num_clients):
        n_k = client_sample_counts[k] if isinstance(client_sample_counts, dict) else client_sample_counts[k]
        dist = np.array(client_class_distributions[k], dtype=np.float32)

        if n_k > 0 and dist.sum() > 0:
            probs = dist / dist.sum()
            # Calculate Shannon Entropy
            non_zero_probs = probs[probs > 0]
            entropy = -np.sum(non_zero_probs * np.log(non_zero_probs))
            norm_entropy = float(entropy / max_entropy)
        else:
            norm_entropy = 0.0

        # Adjust sample count by diagnostic diversity bonus
        tilde_n = n_k * (1.0 + lambda_div * norm_entropy)
        adjusted_counts.append(tilde_n)

    total_adjusted = sum(adjusted_counts)
    assert total_adjusted > 0, "Total adjusted weight must be positive."
    weights = [c / total_adjusted for c in adjusted_counts]
    return weights

def aggregate_fed_cwa(client_models, client_sample_counts, client_class_distributions, num_classes=5, lambda_div=0.5):
    """
    Aggregates client models using Fed-CWA (Class-Weighted Aggregation).
    """
    num_clients = len(client_models)
    weights = compute_client_entropy_weights(
        client_sample_counts, client_class_distributions, num_classes=num_classes, lambda_div=lambda_div
    )

    state_dicts = []
    for m in client_models:
        if hasattr(m, "state_dict"):
            state_dicts.append(m.state_dict())
        else:
            state_dicts.append(m)

    global_state_dict = copy.deepcopy(state_dicts[0])
    for key in global_state_dict.keys():
        if global_state_dict[key].is_floating_point():
            global_state_dict[key] = torch.zeros_like(global_state_dict[key])
            for k in range(num_clients):
                global_state_dict[key] += weights[k] * state_dicts[k][key]
        else:
            global_state_dict[key] = state_dicts[0][key]

    return global_state_dict, weights

def get_client_smooth_class_weights(client_labels, num_classes=5, tau=0.35):
    """
    Computes smoothed inverse class weights for client-local loss:
    w(c) = ( total / (num_classes * max(count_c, 1)) )^tau
    """
    counts = np.bincount(client_labels, minlength=num_classes).astype(np.float32)
    total = len(client_labels)
    raw_weights = total / (num_classes * np.maximum(counts, 1.0))
    # Apply smoothing exponent
    smoothed_weights = np.power(raw_weights, tau)
    # Normalize so mean weight is 1.0
    smoothed_weights = smoothed_weights / smoothed_weights.mean()
    return torch.tensor(smoothed_weights, dtype=torch.float32)
