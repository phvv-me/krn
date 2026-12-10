"""Correctness folder C3 (grid sync): the sum over the blocks at each position, in int64 NumPy arithmetic.

Every thread stores its integer part plus one, the grid barrier orders all stores before any read, and each thread then
sums what every block stored at its position within the block. The reference is that sum, tiled over the grid.
"""

import numpy as np

THREADS = 256


def reference(values: np.ndarray) -> np.ndarray:
    """The sum over the blocks at each position within a block, repeated for every block, as float64."""
    stored = np.floor(values).astype(np.int64).reshape(-1) + 1
    padded = np.pad(stored, (0, -stored.size % THREADS))
    rows = padded.reshape(-1, THREADS)
    return np.tile(rows.sum(axis=0), rows.shape[0])[: stored.size]


def padded_words(values):
    """The other implementations take full integer rows. Padding contributes zero after their increment."""
    words = np.floor(values).astype(np.int32).reshape(-1)
    return np.pad(words, (0, -words.size % THREADS), constant_values=-1)


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    (x,) = inputs
    decoded, operands, moved = prepare_decoded(dtype, inputs, x.size)
    return decoded, operands, moved + 8 * x.size
