"""GPU MODE problem 6 in NumPy: the valid correlation in float32, on the host."""

import numpy as np
from kbench import setup


def conv1d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    if x.shape[0] < w.shape[0]:
        return x[:0]
    return np.correlate(x, w, mode="valid").astype(np.float32)


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv1d)(x, w))
