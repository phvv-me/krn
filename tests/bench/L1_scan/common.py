"""KernelBench level 1, the scans along rows, in float64."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def cumprod(x: np.ndarray) -> np.ndarray:
    """The running product of each row in float64, the oracle for a float32 scan."""
    return np.cumprod(x.astype(np.float64), axis=1)


def reverse(x: np.ndarray) -> np.ndarray:
    """Suffix sums of each row in float64: flip, accumulate, flip back."""
    return np.cumsum(x.astype(np.float64)[:, ::-1], axis=1)[:, ::-1]


def exclusive(x: np.ndarray) -> np.ndarray:
    """Prefix sums of each row before its own element, in float64: the first column is zero."""
    inclusive = np.cumsum(x.astype(np.float64), axis=1)
    return np.concatenate([np.zeros((x.shape[0], 1)), inclusive[:, :-1]], axis=1)


def masked(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The prefix sums of x where the mask is kept (at least one half), in float64."""
    return np.cumsum(x.astype(np.float64) * (mask >= 0.5), axis=1)


REFERENCES = {
    "cumprod": cumprod,
    "reverse": reverse,
    "exclusive": exclusive,
    "masked": masked,
}


def reference(*inputs: np.ndarray, scan: str) -> np.ndarray:
    return REFERENCES[scan](*inputs)
