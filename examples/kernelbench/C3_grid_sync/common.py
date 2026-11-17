"""Correctness folder C3 (grid sync): the sum over the blocks at each position, in int64 NumPy arithmetic.

Every thread stores its integer part plus one, the grid barrier orders all stores before any read, and each thread then
sums what every block stored at its position within the block. The reference is that sum, tiled over the grid.
"""

import numpy as np

THREADS = 256


def reference(values: np.ndarray) -> np.ndarray:
    """The sum over the blocks at each position within a block, repeated for every block, as float64."""
    stored = np.floor(values).astype(np.int64) + 1
    per_position = stored.reshape(-1, THREADS).sum(axis=0)
    return np.tile(per_position, stored.size // THREADS).astype(np.float64)
