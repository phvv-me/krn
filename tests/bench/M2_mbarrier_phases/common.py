"""Correctness folder M2 (mbarrier phases): each value doubled between two phases, plus one, in int64 NumPy."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def reference(values: np.ndarray) -> np.ndarray:
    """Twice the integer part of each value, plus one, as int64."""
    return (2 * np.floor(values).astype(np.int64) + 1).reshape(-1)
