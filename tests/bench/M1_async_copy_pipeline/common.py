"""Correctness folder M1 (async copy pipeline): the sum of each row's 8-column tiles, in int64 NumPy arithmetic.

Column j of the result is the sum over every k with k mod 8 equal to j, which is the accumulation of the tiles of a
row loop over k in order.
"""

import numpy as np


def reference(values: np.ndarray) -> np.ndarray:
    """The row sums of the 8-column tiles, shape (rows, 8) flattened, as int64."""
    return np.floor(values).astype(np.int64).reshape(values.shape[0], -1, 8).sum(axis=1).reshape(-1)


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    return prepare_decoded(dtype, inputs, inputs[0].shape[0] * 8)
