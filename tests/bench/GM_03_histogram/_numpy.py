"""GPU MODE problem 3 in NumPy: the counts of 256 byte codes, on the host."""

import numpy as np
from kbench import setup


def histogram(codes: np.ndarray) -> np.ndarray:
    return np.bincount(codes.astype(np.int64), minlength=256).astype(np.uint32)


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(bench(histogram)(codes))
