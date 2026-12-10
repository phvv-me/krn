"""Correctness folder C4 (cluster and distributed shared memory): each block takes its partner block's values, in int64.

A cluster is two consecutive blocks, so block b pairs with block b ^ 1. The reference swaps the rows of each pair.
"""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def paired_words(values):
    """Fill an unpaired final block with a copy of its logical row to complete its two-block cluster."""
    words = np.floor(values).astype(np.int32)
    return np.concatenate((words, words[-1:])) if len(words) % 2 else words


def reference(values: np.ndarray) -> np.ndarray:
    """Each block's row replaced by its partner's row, flattened, as int64."""
    partners = np.arange(len(values)) ^ 1
    return np.floor(values[np.minimum(partners, len(values) - 1)]).astype(np.int64).reshape(-1)
