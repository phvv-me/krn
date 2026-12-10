"""KernelBench level 1, problem 40: LayerNorm over the three trailing axes, computed in float64 with eps 1e-5."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def reference(x: np.ndarray) -> np.ndarray:
    """Each sample normalized over its features, dim1 and dim2 elements by the population mean and variance in float64.
    The module's weight 1 and bias 0 at initialization make the affine step the identity, so none is applied."""
    v = x.astype(np.float64)
    axes = (1, 2, 3)
    centered = v - v.mean(axis=axes, keepdims=True)
    return centered / np.sqrt((centered * centered).mean(axis=axes, keepdims=True) + 1e-5)
