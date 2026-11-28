"""GPU MODE problem 4 in NumPy: the BT.601 luma of RGB pixels in float32, on the host."""

import numpy as np
from kbench import setup


def grayscale(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


@setup
def check(data, bench):
    (rgb,) = data.inputs
    data.check(bench(grayscale)(rgb))
