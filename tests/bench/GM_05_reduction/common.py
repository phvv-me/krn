"""GPU MODE problem 5, Reduction: the sum of float32 values, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The sum in float64, as a one-element array."""
    return np.array([x.astype(np.float64).sum()])


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    return prepare_decoded(dtype, inputs, 1)
