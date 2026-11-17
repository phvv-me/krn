"""`for b, c in items(n, m)` on every device `krn.devices()` lists, against NumPy: the pairs of a ragged 5 by 37 grid
are each owned once, a three-count loop writes its last two axes swapped, and names that do not match their counts or
assign a pair are refused by name at capture."""

import numpy as np
import pytest

import krn
from krn.errors import CaptureError
from tests.kernels import items_callers as callers


def test_pairs_of_a_ragged_grid_are_each_owned_once_on_every_device() -> None:
    x = np.random.default_rng(3).uniform(-2.0, 2.0, (5, 37)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.pairs[device](x, out)
        np.testing.assert_array_equal(out, 2.0 * x, err_msg=f"pairs on {device}")


def test_three_counts_swap_the_last_two_axes_on_every_device() -> None:
    x = np.random.default_rng(5).uniform(-2.0, 2.0, (3, 4, 5)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros((3, 5, 4), np.float32)
        callers.transpose_last_two[device](x, out)
        np.testing.assert_array_equal(out, np.transpose(x, (0, 2, 1)), err_msg=f"transpose on {device}")


def test_names_that_do_not_match_the_counts_are_refused() -> None:
    x = np.zeros((5, 37), np.float32)
    with pytest.raises(CaptureError, match="one name for each count"):
        callers.mismatched[krn.device()](x, np.zeros_like(x))


def test_a_pair_name_cannot_be_assigned() -> None:
    x = np.zeros((5, 37), np.float32)
    with pytest.raises(CaptureError, match="the loop owns it"):
        callers.assigns_the_pair[krn.device()](x, np.zeros_like(x))
