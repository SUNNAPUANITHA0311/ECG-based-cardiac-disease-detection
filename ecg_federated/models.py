"""Models module wrapper for the pip package.
Re‑exports the model factory from the original `src.models` module.
"""

from src.models import get_model

__all__ = ["get_model"]
