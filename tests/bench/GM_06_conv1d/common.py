"""GPU MODE problem 6, 1D convolution: the valid correlation, computed in float64."""

import numpy as np


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """out[i] = sum_k x[i + k] w[k] over the valid positions, in float64 (np.correlate, which needs no flip)."""
    if x.size < w.size:
        return np.empty(0, dtype=np.float64)
    return np.correlate(x.astype(np.float64), w.astype(np.float64), mode="valid")


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    windows = inputs[0].size - inputs[1].size + 1
    if windows <= 0:
        return inputs, (), 0
    return prepare_decoded(dtype, inputs, windows)
