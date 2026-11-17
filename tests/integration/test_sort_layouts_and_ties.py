"""The stable order of `krn.frontend.sort.sort_row` on every device `krn.devices()` lists, at the shared sizes and in
the four layouts of test_scan_layouts.py, over the float32 total order of test_sort.py: -NaN below -inf, -0.0 below
+0.0, +NaN above +inf, and equal keys in index order both ways. Each order is NumPy's stable argsort of the same keys.
The top-k is the first k of the descending order, checked where the boundary falls inside a tie group. A NaN is ranked
by its bits and never fails a row. The total order is also written out for one row by hand. sort_row takes host keys,
so a layout is a host view copied on upload. krn has no public sort, argsort or top-k, so this file checks the one
route it has."""

import numpy as np
import pytest

import krn
from krn.frontend.sort import sort_row
from tests.integration.test_scan_layouts import LAYOUTS, SIZES, laid_out
from tests.integration.test_sort import bits_of, float32_keys, reference

TIES = np.array([0x7FC00000, 0xFFC00000, 0x80000000, 0x00000000, 0x3F800000], np.uint32)  # +NaN, -NaN, -0.0, +0.0, 1.0


@pytest.mark.parametrize("descending", [False, True], ids=["ascending", "descending"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_stable_order_of_float_keys_is_exact_at_the_shared_sizes_on_every_device(
    descending: bool, layout: str
) -> None:
    rng = np.random.default_rng(401)
    for n in SIZES:
        keys = float32_keys(bits_of(rng, n))
        want_order, want_keys = reference(keys, descending)
        for device in krn.devices():
            order, sorted_keys = sort_row(device, laid_out(keys, layout), descending=descending)
            assert np.array_equal(order, want_order), (device.target.arch, layout, n, descending)
            assert np.array_equal(sorted_keys, want_keys), (device.target.arch, layout, n, descending)


def test_the_top_k_keeps_the_lowest_indices_of_a_tie_group_at_the_boundary_on_every_device() -> None:
    rng = np.random.default_rng(403)
    for n in SIZES:
        keys = float32_keys(TIES[rng.integers(0, TIES.size, n)])  # five values, so every key ties many times
        want_order, _ = reference(keys, descending=True)
        ks = sorted({k for k in (1, 2, 3, n // 2, n) if 1 <= k <= n})
        for device in krn.devices():
            order, _ = sort_row(device, keys, descending=True)
            for k in ks:
                assert np.array_equal(order[:k], want_order[:k]), (device.target.arch, n, k)


def test_the_top_k_ranks_nans_by_their_bits_and_never_fails_on_every_device() -> None:
    """Descending order of signed NaNs, infinities and zeros by bit pattern: +NaN leads, -NaN ends, no row fails."""
    keys = float32_keys(
        np.array(
            [0xFFC00000, 0x7FC00000, 0xFF800000, 0x3F800000, 0x80000000, 0x7F800000, 0xBF800000, 0x00000000], np.uint32
        )
    )  # -NaN, +NaN, -inf, 1.0, -0.0, +inf, -1.0, +0.0
    want = [1, 5, 3, 7, 4, 6, 2, 0]  # +NaN, +inf, 1.0, +0.0, -0.0, -1.0, -inf, -NaN
    for device in krn.devices():
        order, _ = sort_row(device, keys, descending=True)
        assert order.tolist() == want, device.target.arch


@pytest.mark.parametrize("bits", [0x80000000, 0x00000000, 0x7FC00000, 0xFFC00000], ids=["-0.0", "+0.0", "+NaN", "-NaN"])
def test_equal_keys_keep_their_indices_in_index_order_both_ways_on_every_device(bits: int) -> None:
    for n in SIZES:
        keys = float32_keys(np.full(n, bits, np.uint32))
        identity = np.arange(n, dtype=np.uint32)
        for device in krn.devices():
            for descending in (False, True):
                order, sorted_keys = sort_row(device, keys, descending=descending)
                assert np.array_equal(order, identity), (device.target.arch, n, descending)
                assert np.array_equal(sorted_keys, keys), (device.target.arch, n, descending)


def test_the_total_order_of_nans_and_signed_zeros_is_written_out_on_every_device() -> None:
    # +NaN, +inf, 1.0, +0.0, -0.0, -1.0, -inf, -NaN
    keys = float32_keys(
        np.array([0x7FC00000, 0x7F800000, 0x3F800000, 0, 0x80000000, 0xBF800000, 0xFF800000, 0xFFC00000], np.uint32)
    )
    ascending = [7, 6, 5, 4, 3, 2, 1, 0]  # -NaN, -inf, -1.0, -0.0, +0.0, 1.0, +inf, +NaN
    for device in krn.devices():
        for descending, want in ((False, ascending), (True, ascending[::-1])):
            order, _ = sort_row(device, keys, descending=descending)
            assert order.tolist() == want, (device.target.arch, descending)
