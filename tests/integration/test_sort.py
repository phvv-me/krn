import numpy as np
import pytest

import krn
from krn.frontend.sort import sort_row

SPECIAL = np.array(
    [
        0x7F800000,
        0xFF800000,
        0x7FC00000,
        0xFFC00000,
        0x7F800001,
        0xFF800001,
        0x80000000,
        0x00000000,
        0x3F800000,
        0xBF800000,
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
