"""KernelBench level 1, problem 47: the sum over the middle axis, kept as an axis of length one, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The sum over axis 1 accumulated in float64, so the oracle is the true sum up to the input's float32 rounding."""
    return np.sum(x, axis=1, keepdims=True, dtype=np.float64)


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    return prepare_decoded(dtype, inputs, inputs[0].shape[0] * inputs[0].shape[2])
