import numpy as np
import pytest

import krn
from krn.compiler.space import ShapeError, geometry
from krn.errors import CaptureError
from krn.facts.targets import Target
from tests.bench.M3_bulk_copy_tma._krn import stage_words

from ..kernels import items_callers as callers


@pytest.mark.parametrize("arch", ["sm_90a", "apple_m4", "neon"])
def test_only_a_strict_bound_on_the_indexed_dimension_limits_the_launch_shape(arch: str) -> None:
    target = Target.of(arch)
    values = np.linspace(-5, 5, 100, dtype=np.float32)
    words = np.empty(256, dtype=np.int32)
    large = np.empty(256, dtype=np.float32)
    for fn, args in ((stage_words, (values, words)), (callers.guarded_output, (large, values))):
        captured = krn.debug.capture(fn, *args, target=target)
        assert geometry(captured, args, 32) == krn.Items(256)
    for fn, args, short in (
        (callers.guard_only_one_input, (values, values, large), "y"),
        (callers.inclusive_bound, (values, large), "x"),
        (callers.read_after_guard, (values, large), "x"),
    ):
        captured = krn.debug.capture(fn, *args, target=target)
        with pytest.raises(ShapeError, match=rf"{short}\.shape\[0\] is 100"):
            geometry(captured, args, 32)


@pytest.mark.hardware
def test_bulk_copy_staging_fills_every_padded_word() -> None:
    for device in krn.devices():
        with device:
            for size in (0, 1, 100, 255, 256, 257):
                values = np.linspace(-4.5, 5.5, size, dtype=np.float32)
                words = np.full(512, -99, np.int32)
                stage_words(values, words)
                np.testing.assert_array_equal(words[:size], np.floor(values))
                np.testing.assert_array_equal(words[size:], 0)


@pytest.mark.hardware
def test_matrix_item_bounds_follow_the_coordinates_on_each_device() -> None:
    values = np.arange(3, dtype=np.float32).reshape(1, 3)
    for device in krn.devices():
        with device:
            for launch in (None, krn.Blocks(1, threads=32)):
                out = np.full((3, 1), -1, np.float32)
                with pytest.raises(ShapeError, match=r"out.shape\[0\] is 1"):
                    callers.pairs(out, values.copy(), launch=launch)
                with pytest.raises(ShapeError, match=r"x.shape\[1\] is 1"):
                    callers.guard_only_rows(out, values.copy(), launch=launch)
                padded = np.full((2, 4), -1, np.float32)
                callers.padded_matrix(values, padded, launch=launch)
                np.testing.assert_array_equal(padded, np.pad(values, ((0, 1), (0, 1))))
                scratch = np.full((1, 1), -1, np.float32)
                callers.write_if_multiple_rows(values, scratch, launch=launch)
                np.testing.assert_array_equal(scratch, [[-1]])
                with pytest.raises(ShapeError, match=r"out.shape\[0\]"):
                    callers.write_if_multiple_rows(values.T, scratch, launch=launch)
                callers.pairs(np.empty((0, 4), np.float32), np.empty((0, 1), np.float32), launch=launch)


@pytest.mark.hardware
def test_atomic_item_bounds_follow_the_guard_on_each_device() -> None:
    values = np.arange(1, 11, dtype=np.int32)
    for device in krn.devices():
        with device:
            for launch in (None, krn.Blocks(1, threads=32)):
                counts = np.full(3, 7, np.int32)
                with pytest.raises(ShapeError, match=r"counts.shape\[0\] is 3"):
                    callers.count_changes(values, counts, launch=launch)
                callers.bounded_changes(values, counts, launch=launch)
                np.testing.assert_array_equal(counts, 7 + values[:3])


def test_pairs_of_a_ragged_grid_are_each_owned_once_on_every_device() -> None:
    x = np.random.default_rng(3).uniform(-2.0, 2.0, (5, 37)).astype(np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            callers.pairs(x, out)
            np.testing.assert_array_equal(out, 2.0 * x, err_msg=f"pairs on {device}")


def test_three_counts_swap_the_last_two_axes_on_every_device() -> None:
    x = np.random.default_rng(5).uniform(-2.0, 2.0, (3, 4, 5)).astype(np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros((3, 5, 4), np.float32)
            callers.transpose_last_two(x, out)
            np.testing.assert_array_equal(out, np.transpose(x, (0, 2, 1)), err_msg=f"transpose on {device}")


def test_items_of_a_rank_four_tensor_counts_each_of_its_axes_on_every_device() -> None:
    x = np.random.default_rng(7).uniform(-2.0, 2.0, (2, 3, 4, 5)).astype(np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            callers.rank_four_doubled(x, out)
            np.testing.assert_array_equal(out, 2.0 * x, err_msg=f"rank four on {device}")


def test_names_that_do_not_match_the_counts_are_refused() -> None:
    x = np.zeros((5, 37), np.float32)
    with pytest.raises(CaptureError, match="one name for each count"):
        callers.mismatched(x, np.zeros_like(x))


def test_a_pair_name_cannot_be_assigned() -> None:
    x = np.zeros((5, 37), np.float32)
    with pytest.raises(CaptureError, match="the loop owns it"):
        callers.assigns_the_pair(x, np.zeros_like(x))
