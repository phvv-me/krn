import numpy as np
import pytest

import krn
from krn.ops.affine_scan import BLOCK, affine_states

BOUNDARY = (1, 2, 3, 31, 32, 33, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 1, 3 * BLOCK, 65_537, 999_999, 1_000_000)
SAMPLE = tuple(int(n) for n in np.random.default_rng(101).integers(1, 1_000_001, 12))


def wrap32(values: np.ndarray) -> np.ndarray:
    return values.astype(np.int64).astype(np.int32)


def affine_want(a: np.ndarray, b: np.ndarray, initial: int) -> np.ndarray:
    """s[i] = a[i] * s[i-1] + b[i] with s[-1] = initial, each step wrapped at 32 bits."""
    states = np.zeros(a.size, np.int32)
    state = initial
    for k in range(a.size):
        state = wrap32(np.array(int(a[k]) * state + int(b[k]), np.int64)).item()
        states[k] = state
    return states


def first_difference(out: np.ndarray, want: np.ndarray) -> list[int]:
    return np.flatnonzero(out != want)[:3].tolist()


def test_integer_prefix_sums_are_exact_with_wraparound_on_every_device() -> None:
    rng = np.random.default_rng(103)
    for device in krn.devices():
        for n in (*BOUNDARY, *SAMPLE):
            values = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
            out = krn.tensor(values, device=device).cumsum(0).numpy()
            want = np.cumsum(values, dtype=np.int32)
            assert np.array_equal(out, want), (device.target.arch, n, first_difference(out, want))


@pytest.mark.parametrize("n", (1, 2, 33, BLOCK + 1, 2 * BLOCK + 1, 3 * BLOCK + 5))
def test_affine_states_are_exact_with_wraparound_on_every_device(n: int) -> None:
    rng = np.random.default_rng(109 + n)
    a = rng.integers(-3, 4, n).astype(np.int32)
    b = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
    initial = 7
    want = affine_want(a, b, initial)
    for device in krn.devices():
        out = affine_states(krn.tensor(a, device=device), krn.tensor(b, device=device), initial).numpy()
        assert np.array_equal(out, want), (device.target.arch, n, first_difference(out, want))
