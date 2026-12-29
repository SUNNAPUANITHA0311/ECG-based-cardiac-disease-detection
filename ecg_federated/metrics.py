"""Metrics module wrapper for the pip package.
Re‑exports functions from the original `src.metrics`.
"""

from src.metrics import (
    compute_all_metrics,
    plot_confusion_matrix,
    plot_roc_curves,
)

__all__ = [
    "compute_all_metrics",
    "plot_confusion_matrix",
    "plot_roc_curves",
]
