"""Correctness folder C4 (cluster and distributed shared memory): each block takes its partner block's values, in int64.

A cluster is two consecutive blocks, so block b pairs with block b ^ 1. The reference swaps the rows of each pair.
"""

import numpy as np

THREADS = 128


def reference(values: np.ndarray) -> np.ndarray:
    """Each block's row replaced by its partner's row, flattened, as float64."""
    stored = np.floor(values).astype(np.int64).reshape(-1, 2, THREADS)
    return stored[:, ::-1, :].reshape(-1).astype(np.float64)
