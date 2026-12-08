"""Hardware discovery helpers."""

from __future__ import annotations


def get_device() -> str:
    """Return the best available compute device without requiring PyTorch."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
