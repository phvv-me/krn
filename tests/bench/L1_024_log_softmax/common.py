"""KernelBench level 1, problem 24: the log softmax of each row, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """x minus the log of the row's sum of exponentials, with the row maximum removed first: stable in float64."""
    v = x.astype(np.float64)
    shifted = v - v.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def prepare(dtype: str, inputs: tuple[np.ndarray, ...]):
    from tests.bench.axis_operations.common import prepare as prepare_axis

    return prepare_axis(dtype, inputs, function="log_softmax")
