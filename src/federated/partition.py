"""
Federated Client Data Partitioning Module.
Supports:
1. IID Partitioning: Uniform class and sample distribution across simulated clients.
2. Non-IID Partitioning:
   - Dirichlet distribution Dir(alpha) modeling realistic continuous label heterogeneity across clinical sites.
   - Pathological skew (each client specializes in a subset of pathologies).

Strictly partitions training data ONLY. Validation and test sets remain centralized at the server.
Saves partition distributions to JSON and CSV for independent auditability.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

CLASS_NAMES = ["CD", "HYP", "MI", "NORM", "STTC"]

def create_iid_partitions(y_train, num_clients=5, seed=42):
    """
    Uniformly partitions training indices across num_clients.
    Each client receives approximately equal numbers of samples from each class.
    """
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(y_train))
    client_indices = {i: [] for i in range(num_clients)}

    for c in range(num_classes):
        c_indices = np.where(y_train == c)[0]
        rng.shuffle(c_indices)
        splits = np.array_split(c_indices, num_clients)
        for i in range(num_clients):
            client_indices[i].extend(splits[i].tolist())

    for i in range(num_clients):
        rng.shuffle(client_indices[i])

    return client_indices

def create_non_iid_dirichlet_partitions(y_train, num_clients=5, alpha=0.5, seed=42):
    """
    Partitions training indices using Dirichlet distribution Dir(alpha) over class labels.
    alpha < 1.0 produces high non-IID class skew (realistic clinical specialization).
    """
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(y_train))
    client_indices = {i: [] for i in range(num_clients)}

    for c in range(num_classes):
        c_indices = np.where(y_train == c)[0]
        rng.shuffle(c_indices)
        num_samples_c = len(c_indices)

        # Sample proportions from Dirichlet
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        # Scale to sample counts
        counts = np.round(proportions * num_samples_c).astype(int)

        # Adjust rounding errors
        diff = num_samples_c - counts.sum()
        counts[rng.choice(num_clients)] += diff

        # Ensure no negative counts
        counts = np.maximum(counts, 0)
        # Final adjustment
        while counts.sum() != num_samples_c:
            if counts.sum() < num_samples_c:
                counts[rng.choice(num_clients)] += 1
            else:
                idx = rng.choice(np.where(counts > 0)[0])
                counts[idx] -= 1

        start = 0
        for i in range(num_clients):
            end = start + counts[i]
            client_indices[i].extend(c_indices[start:end].tolist())
            start = end

    for i in range(num_clients):
        rng.shuffle(client_indices[i])

    return client_indices

def summarize_partitions(client_indices, y_train, class_names=CLASS_NAMES):
    """
    Produces a summary dataframe of class distributions across simulated clients.
    """
    summary = []
    num_classes = len(class_names)

    for client_id, indices in client_indices.items():
        client_labels = y_train[indices]
        counts = np.bincount(client_labels, minlength=num_classes)
        total = len(client_labels)

        row = {"Client_ID": f"Simulated_Site_{client_id + 1}", "Total_Samples": total}
        for c_idx, c_name in enumerate(class_names):
            row[f"{c_name}_count"] = int(counts[c_idx])
            row[f"{c_name}_pct"] = round((counts[c_idx] / total) * 100.0, 2) if total > 0 else 0.0

        summary.append(row)

    return pd.DataFrame(summary)

def save_partition_manifest(client_indices, summary_df, output_dir, partition_name="non_iid"):
    """
    Saves partition mapping and distribution tables to disk.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / f"client_partitions_{partition_name}.json"
    with open(json_path, "w") as f:
        # Save index counts and indices
        manifest = {
            "partition_type": partition_name,
            "num_clients": len(client_indices),
            "client_sample_counts": {k: len(v) for k, v in client_indices.items()},
            "client_indices": {k: [int(x) for x in v] for k, v in client_indices.items()}
        }
        json.dump(manifest, f, indent=4)

    csv_path = out_path / f"client_distribution_{partition_name}.csv"
    summary_df.to_csv(csv_path, index=False)

    print(f"Saved partition manifest: {json_path}")
    print(f"Saved distribution table: {csv_path}")
