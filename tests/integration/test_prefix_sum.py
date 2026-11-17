"""The multi-block prefix scans of `krn.lib.tensor_prefix` on every device `krn.devices()` lists.

Integers are exact against NumPy at the same width, wrap included, at the block boundaries (1, 2, 3, the chunk size and
its neighbours, the second and third chunk levels) and at a random sample up to one million elements: sums, products,
exclusive, reverse and masked forms, and the affine recurrence (its oracle wraps each step). Floats are checked against
a float64 prefix with the relative bound of GM_02 (1e-4), which the three-launch order keeps with a wide margin on
uniform values in [0, 1). Not every length from 1 to one million is run: each length is a separate capture, so the set
is the boundaries plus a fixed random sample.
"""

from typing import TypedDict

import numpy as np
import pytest

import krn
from krn import Tensor
from krn.lib.tensor_prefix import BLOCK, affine_states, prefix_product, prefix_sum


class SumOptions(TypedDict, total=False):
    exclusive: bool
    reverse: bool


BOUNDARY = (1, 2, 3, 31, 32, 33, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 1, 3 * BLOCK, 65_537, 999_999, 1_000_000)
SAMPLE = tuple(int(n) for n in np.random.default_rng(101).integers(1, 1_000_001, 12))
RELATIVE_BOUND = 1e-4  # GM_02's tolerance, on the float64 prefix
OPTIONS = ({"exclusive": True}, {"reverse": True}, {"exclusive": True, "reverse": True})


def wrap32(values: np.ndarray) -> np.ndarray:
    return values.astype(np.int64).astype(np.int32)


def exclusive_of(inclusive: np.ndarray, identity: int) -> np.ndarray:
    return np.concatenate([np.array([identity], np.int32), inclusive[:-1]])


def sum_want(values: np.ndarray, *, exclusive: bool = False, reverse: bool = False) -> np.ndarray:
    """NumPy's exclusive or reverse sum of int32 values, wrapped at 32 bits."""
    source = values[::-1] if reverse else values
    inclusive = np.cumsum(source, dtype=np.int32)
    out = exclusive_of(inclusive, 0) if exclusive else inclusive
    return out[::-1] if reverse else out


def product_want(values: np.ndarray, *, exclusive: bool = False, reverse: bool = False) -> np.ndarray:
    source = values[::-1] if reverse else values
    inclusive = np.cumprod(source, dtype=np.int32)
    out = exclusive_of(inclusive, 1) if exclusive else inclusive
    return out[::-1] if reverse else out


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
            out = prefix_sum(krn.tensor(values, device=device)).numpy()
            want = sum_want(values)
            assert np.array_equal(out, want), (device.target.arch, n, first_difference(out, want))


@pytest.mark.parametrize("options", OPTIONS, ids=["exclusive", "reverse", "exclusive-reverse"])
def test_integer_prefix_sum_options_are_exact_on_every_device(options: SumOptions) -> None:
    rng = np.random.default_rng(104)
    for device in krn.devices():
        for n in (1, 2, 33, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 1, 3 * BLOCK + 5):
            values = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
            out = prefix_sum(krn.tensor(values, device=device), **options).numpy()
            want = sum_want(values, **options)
            assert np.array_equal(out, want), (device.target.arch, options, n, first_difference(out, want))


def test_integer_masked_prefix_sums_add_nothing_for_the_dropped_elements_on_every_device() -> None:
    rng = np.random.default_rng(105)
    for device in krn.devices():
        for n in (1, 33, BLOCK + 1, 2 * BLOCK + 1, 65_537):
            values = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
            keep = rng.integers(0, 2, n).astype(bool)
            out = prefix_sum(krn.tensor(values, device=device), where=krn.tensor(keep, device=device)).numpy()
            want = sum_want(np.where(keep, values, np.int32(0)))
            assert np.array_equal(out, want), (device.target.arch, n, first_difference(out, want))


def test_integer_prefix_products_are_exact_with_wraparound_on_every_device() -> None:
    rng = np.random.default_rng(107)
    for device in krn.devices():
        for n in (1, 2, 33, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 1, 3 * BLOCK + 5):
            values = rng.choice(np.array([-3, -1, 1, 3, 5], np.int32), n)
            out = prefix_product(krn.tensor(values, device=device)).numpy()
            want = product_want(values)
            assert np.array_equal(out, want), (device.target.arch, n, first_difference(out, want))


@pytest.mark.parametrize("options", OPTIONS, ids=["exclusive", "reverse", "exclusive-reverse"])
def test_integer_prefix_product_options_are_exact_on_every_device(options: SumOptions) -> None:
    rng = np.random.default_rng(108)
    for device in krn.devices():
        for n in (1, 33, BLOCK + 1, 2 * BLOCK + 1):
            values = rng.choice(np.array([-3, -1, 1, 3, 5], np.int32), n)
            out = prefix_product(krn.tensor(values, device=device), **options).numpy()
            want = product_want(values, **options)
            assert np.array_equal(out, want), (device.target.arch, options, n, first_difference(out, want))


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


@pytest.mark.parametrize("n", (*BOUNDARY, *SAMPLE[:4]))
def test_float_prefix_sums_stay_within_the_relative_bound_on_every_device(n: int) -> None:
    values = np.random.default_rng(111 + n).random(n, dtype=np.float32)
    exact = np.cumsum(values.astype(np.float64))
    for device in krn.devices():
        out = prefix_sum(krn.tensor(values, device=device)).numpy().astype(np.float64)
        error = np.abs(out - exact) / exact
        assert error.max() <= RELATIVE_BOUND, (device.target.arch, n, float(error.max()))


@pytest.mark.parametrize("n", (1, 2, 33, BLOCK + 1, 2 * BLOCK + 1, 3 * BLOCK + 5))
def test_float_prefix_products_stay_within_the_relative_bound_on_every_device(n: int) -> None:
    values = (1.0 + np.random.default_rng(113 + n).uniform(-5e-4, 5e-4, n)).astype(np.float32)
    exact = np.cumprod(values.astype(np.float64))
    for device in krn.devices():
        out = prefix_product(krn.tensor(values, device=device)).numpy().astype(np.float64)
        error = np.abs(out - exact) / np.abs(exact)
        assert error.max() <= RELATIVE_BOUND, (device.target.arch, n, float(error.max()))


def test_a_prefix_scan_takes_a_vector_and_refuses_a_matrix_by_name() -> None:
    device = next(iter(krn.devices()))
    matrix: Tensor = krn.tensor(np.zeros((2, 3), np.float32), device=device)
    with pytest.raises(TypeError, match="takes a vector, and this tensor has rank 2"):
        prefix_sum(matrix)
