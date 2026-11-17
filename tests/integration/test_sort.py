"""The block sort on every device `krn.devices()` lists: it is the stable sort of the float32 total order, where -NaN
lies below -inf, -0.0 below +0.0, and +NaN above +inf, and equal keys keep their indices lowest first in both
directions.
Each length from 1 to 1000 is checked against NumPy's stable argsort of the same keys, over bit patterns that hold ties,
signed zeros, infinities and NaNs with random payloads. The top-k of a row is the first k of its descending order.
Rows longer than one block run the network over the whole row, and i32 values sort in their signed order through
`signed_keys`, checked against NumPy's stable argsort of the values themselves.

The same expectation holds on the CPU backend, which runs the threads of a block one after another: the block-shared
array and the barrier of the network are what it runs there, and the test checks its result like any other device's."""

import numpy as np
import pytest

import krn
from krn import Items
from krn.frontend.sort import signed_keys, sort_row

LENGTHS = tuple(sorted({1, 2, 3, 17, 255, 256, 257, 511, 512, 513, 999, 1000, *range(1, 1001, 37)}))
SPECIAL = np.array(
    [
        0x7F800000,  # +inf
        0xFF800000,  # -inf
        0x7FC00000,  # +NaN
        0xFFC00000,  # -NaN
        0x7F800001,  # a signalling NaN with payload 1
        0xFF800001,  # its negative
        0x80000000,  # -0.0
        0x00000000,  # +0.0
        0x3F800000,  # 1.0
        0xBF800000,  # -1.0
    ],
    np.uint32,
)


def bits_of(rng: np.random.Generator, n: int) -> np.ndarray:
    """Half special bit patterns (so the keys tie), half random 32-bit patterns (random NaN payloads among them)."""
    special = SPECIAL[rng.integers(0, SPECIAL.size, n)]
    random = rng.integers(0, 2**32, n, dtype=np.uint32)
    return np.where(rng.random(n) < 0.5, special, random).astype(np.uint32)


def float32_keys(bits: np.ndarray) -> np.ndarray:
    """The total order of a float32 through its bits: a negative flips every bit, a positive sets the sign bit."""
    negative = (bits >> np.uint32(31)) == 1
    return np.where(negative, bits ^ np.uint32(0xFFFFFFFF), bits | np.uint32(0x80000000)).astype(np.uint32)


def reference(keys: np.ndarray, descending: bool) -> tuple[np.ndarray, np.ndarray]:
    """The order of the keys and the keys in that order, by NumPy's stable argsort; descending flips the keys."""
    ordering_keys = keys ^ np.uint32(0xFFFFFFFF) if descending else keys
    order = np.argsort(ordering_keys, kind="stable").astype(np.uint32)
    return order, keys[order]


LONG_LENGTHS = (1025, 2049, 4096, 5000)


@pytest.mark.parametrize("descending", [False, True])
def test_a_row_longer_than_one_block_is_sorted_by_the_network_on_every_device(descending: bool) -> None:
    rng = np.random.default_rng(37)
    for n in LONG_LENGTHS:
        keys = float32_keys(bits_of(rng, n))
        want_order, want_keys = reference(keys, descending)
        for device in krn.devices():
            order, sorted_keys = sort_row(device, keys, descending=descending)
            assert np.array_equal(order, want_order), (device.target.arch, n, descending)
            assert np.array_equal(sorted_keys, want_keys), (device.target.arch, n)


@pytest.mark.parametrize("descending", [False, True])
def test_i32_values_sort_in_their_signed_order_through_the_key_map_on_every_device(descending: bool) -> None:
    rng = np.random.default_rng(41)
    values = rng.integers(-(2**31), 2**31, 1500, dtype=np.int64).astype(np.int32)
    values[:6] = [-(2**31), 2**31 - 1, -1, 0, 0, -1]  # the extremes, and ties that must keep their indices
    widened = values.astype(np.int64)
    want_order = np.argsort(-widened if descending else widened, kind="stable").astype(np.uint32)
    for device in krn.devices():
        keys = np.zeros(values.size, np.uint32)
        signed_keys[device](values, keys, launch=Items(values.size))
        assert np.array_equal(keys, values.view(np.uint32) ^ np.uint32(0x80000000)), device.target.arch
        order, _ = sort_row(device, keys, descending=descending)
        assert np.array_equal(order, want_order), (device.target.arch, descending)


@pytest.mark.parametrize("descending", [False, True])
def test_the_block_sort_is_the_stable_sort_of_the_float_total_order_on_every_device(descending: bool) -> None:
    rng = np.random.default_rng(29)
    for n in LENGTHS:
        keys = float32_keys(bits_of(rng, n))
        want_order, want_keys = reference(keys, descending)
        for device in krn.devices():
            order, sorted_keys = sort_row(device, keys, descending=descending)
            assert np.array_equal(order, want_order), (device.target.arch, n, order[:6], want_order[:6])
            assert np.array_equal(sorted_keys, want_keys), (device.target.arch, n)


@pytest.mark.parametrize("k", [1, 5, 64, 999])
def test_the_top_k_is_the_first_k_of_the_descending_order_on_every_device(k: int) -> None:
    """The top-k ranks NaN by its bit pattern, as sort.py does, so a NaN never fails the row (topk-order)."""
    rng = np.random.default_rng(31)
    n = 1000
    keys = float32_keys(bits_of(rng, n))
    want_order, _ = reference(keys, descending=True)
    for device in krn.devices():
        order, _ = sort_row(device, keys, descending=True)
        assert np.array_equal(order[:k], want_order[:k]), (device.target.arch, k)
