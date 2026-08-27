from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Random seed value.

    Returns:
        None.

    Raises:
        None.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the device used for training.

    Args:
        None.

    Returns:
        A torch.device instance.

    Raises:
        None.
    """

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dataset_slug(dataset_name: str) -> str:
    """Convert a dataset name into a filesystem-safe slug.

    Args:
        dataset_name: Human-readable dataset name.

    Returns:
        Lowercase slug with dashes replaced by underscores.

    Raises:
        None.
    """

    return dataset_name.lower().replace("-", "_")
