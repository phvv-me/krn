"""The scans along rows in float64, the oracle for a float32 scan, and those of an int32 vector, which wrap."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare

MULTIPLIER = np.uint64(2654435761)


def mixed(codes: np.ndarray) -> np.ndarray:
    """The int32 word of each pattern k: k times 2654435761 modulo 2^32, read as signed."""
    return ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)


def cumprod(x: np.ndarray) -> np.ndarray:
    return np.cumprod(x.astype(np.float64), axis=1)


def reverse(x: np.ndarray) -> np.ndarray:
    """Suffix sums of each row: flip, accumulate, flip back."""
    return np.cumsum(x.astype(np.float64)[:, ::-1], axis=1)[:, ::-1]


def exclusive(x: np.ndarray) -> np.ndarray:
    """Prefix sums of each row before its own element: the first column is zero."""
    inclusive = np.cumsum(x.astype(np.float64), axis=1)
    return np.concatenate([np.zeros((x.shape[0], 1)), inclusive[:, :-1]], axis=1)


def masked(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The prefix sums of x where the mask is kept (at least one half)."""
    return np.cumsum(x.astype(np.float64) * (mask >= 0.5), axis=1)


def wrapped(codes: np.ndarray) -> np.ndarray:
    """The inclusive and the exclusive sums of the int32 words, each the exact sum's low 32 bits read as signed. An
    int64 holds every partial sum of up to 2^32 words exactly."""
    values = mixed(codes).astype(np.int64)
    inclusive = np.cumsum(values)
    exact = np.stack([inclusive, inclusive - values], axis=1)
    return ((exact + 2**31) % 2**32 - 2**31).astype(np.float64)


REFERENCES = {"cumprod": cumprod, "reverse": reverse, "exclusive": exclusive, "masked": masked, "wrapped": wrapped}


def reference(*inputs: np.ndarray, scan: str) -> np.ndarray:
    return REFERENCES[scan](*inputs)
