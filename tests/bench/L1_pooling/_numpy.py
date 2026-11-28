"""KernelBench level 1, the poolings in NumPy: `sliding_window_view` over the padded input, strided and dilated,
reduced over the window's axes."""

from functools import partial

import numpy as np
from kbench import setup
from numpy.lib.stride_tricks import sliding_window_view


def pool(x: np.ndarray, kind: str, kernel: int, stride: int, padding: int = 0, dilation: int = 1) -> np.ndarray:
    rank = x.ndim - 2
    pads = ((0, 0), (0, 0), *((padding, padding),) * rank)
    padded = np.pad(x, pads, constant_values=-np.inf if kind == "max" else 0.0)
    windows = sliding_window_view(padded, (dilation * (kernel - 1) + 1,) * rank, axis=tuple(range(2, x.ndim)))
    windows = windows[(..., *(slice(None, None, stride),) * rank, *(slice(None, None, dilation),) * rank)]
    taps = tuple(range(x.ndim, x.ndim + rank))
    return windows.max(axis=taps) if kind == "max" else windows.mean(axis=taps)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(partial(pool, **data.params))(x))
