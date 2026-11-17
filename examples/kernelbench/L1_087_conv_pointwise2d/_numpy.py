"""KernelBench level 1, problem 87 in NumPy: the pointwise 2D convolution, a channel mix at every pixel, in float32."""

import numpy as np
from kbench import setup


def pointwise_conv2d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.einsum("nixy,oi->noxy", x, w[:, :, 0, 0])


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(pointwise_conv2d)(x, w))
