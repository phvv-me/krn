"""KernelBench level 1, problem 87: a pointwise 2D convolution, a channel mix at every pixel, in float64."""

import numpy as np

from tests.bench.L1_convolution.common import prepare as prepare


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The 1 by 1 cross-correlation: each pixel's channel vector times the filter matrix, in float64."""
    return np.einsum("nixy,oi->noxy", x.astype(np.float64), w[:, :, 0, 0].astype(np.float64))
