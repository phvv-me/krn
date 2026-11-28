"""KernelBench level 1, problem 99 in NumPy: the triplet margin loss with margin 1, in float32, on the host."""

import numpy as np
from kbench import setup

MARGIN, EPS = np.float32(1.0), np.float32(1e-6)


def triplet(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    d_positive = np.sqrt(np.sum((anchor - positive + EPS) ** 2, axis=1))
    d_negative = np.sqrt(np.sum((anchor - negative + EPS) ** 2, axis=1))
    return np.array([np.mean(np.maximum(d_positive - d_negative + MARGIN, np.float32(0)))], dtype=np.float32)


@setup
def check(data, bench):
    anchor, positive, negative = data.inputs
    data.check(bench(triplet)(anchor, positive, negative))
