"""
Deterministic Seeding Utility for PYROS (Phase I)
Ensures bitwise reproducibility across NumPy, Python standard library,
and PyTorch (CPU and CUDA).
"""

import os
import random
import numpy as np


def set_seed(seed: int = 42) -> int:
    """
    Set fixed random seeds across all active random number generators.

    Args:
        seed (int): The integer random seed (default: 42).

    Returns:
        int: The active seed value.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        # PyTorch not yet installed in active environment
        pass

    return seed


if __name__ == "__main__":
    active_seed = set_seed(42)
    print(f"[PYROS] Deterministic seed set successfully: {active_seed}")
