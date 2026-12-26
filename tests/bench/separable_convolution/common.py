"""KernelBench level 1, problem 86, a depthwise 2D convolution with stride 1 and padding 1 and then a pointwise 1 by 1
convolution, and problem 87, a pointwise one alone, in float64."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tests.bench.common.py.block_operands import prepare_decoded

PADDING = 1


def pointwise(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each pixel's channel vector times the filter matrix."""
    return np.einsum("ncxy,oc->noxy", x.astype(np.float64), w[:, :, 0, 0].astype(np.float64))


def reference(x: np.ndarray, *weights: np.ndarray) -> np.ndarray:
    """The depthwise stage, where there is one, on the zero-padded input: each channel's windows times that channel's
    taps, summed over the taps. The pointwise stage then mixes the channels at every pixel."""
    *depthwise, mixing = weights
    for taps in depthwise:
        padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING)))
        windows = sliding_window_view(padded, taps.shape[2:], axis=(2, 3))
        x = np.einsum("ncxyij,cij->ncxy", windows, taps[:, 0].astype(np.float64))
    return pointwise(x, mixing)


def prepare(dtype, inputs):
    x, *depthwise, mixing = inputs
    decoded, operands, traffic = prepare_decoded(dtype, inputs, x.shape[0] * mixing.shape[0] * x.shape[2] * x.shape[3])
    return decoded, operands, traffic + 8 * x.size * len(depthwise)
