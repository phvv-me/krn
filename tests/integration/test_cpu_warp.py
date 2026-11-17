"""Warp shuffles, votes and sums on every device `krn.devices()` lists, against NumPy with the device's own warp width
(`device.target.warp_size`: 32 on NVIDIA and Apple, 1 on the CPU row, where a warp is one lane). A lane reads another
lane of its warp only through a shuffle, so on the CPU every shuffle returns the lane's own value and the expectations
follow from the width."""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import TargetError

BLOCKS = 8


@kernel
def xor_partner(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_xor(x[i], 1)


@kernel
def down_by_one(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_down(x[i], 1)


@kernel
def warp_total(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def any_positive(x: Vector[T.i32], out: Vector[T.u1]) -> None:
    i = grid.thread_rank()
    out[i] = warp.any(x[i] > 0)


def _per_warp(values: np.ndarray, width: int) -> np.ndarray:
    return values.reshape(-1, width)


def test_xor_one_swaps_each_warps_neighbouring_lanes_on_every_device() -> None:
    for device in krn.devices():
        width = device.target.warp_size
        threads = width * 2
        x = np.arange(BLOCKS * threads, dtype=np.float32)
        out = np.zeros_like(x)
        xor_partner[device](x, out, launch=Blocks(BLOCKS, threads=threads))
        rows = _per_warp(x, width)
        source = np.arange(width) ^ 1  # lane l reads lane l ^ 1 when that lane is in its warp, else its own value
        source = np.where(source < width, source, np.arange(width))
        np.testing.assert_array_equal(out, rows[:, source].reshape(-1), err_msg=str(device.target.arch))


def test_shfl_down_reads_the_next_lane_and_keeps_the_last_lane_on_every_device() -> None:
    for device in krn.devices():
        width = device.target.warp_size
        threads = width * 2
        x = np.arange(BLOCKS * threads, dtype=np.float32)
        out = np.zeros_like(x)
        down_by_one[device](x, out, launch=Blocks(BLOCKS, threads=threads))
        rows = _per_warp(x, width)
        expected = rows.copy()
        expected[:, :-1] = rows[:, 1:]
        np.testing.assert_array_equal(out, expected.reshape(-1), err_msg=str(device.target.arch))


def test_a_warp_sum_gives_each_lane_the_warps_total_on_every_device() -> None:
    """Every target but the CPU sums its warp, and the CPU refuses warp.sum by name: its one-lane warp has no total
    of 32 lanes to give, and the value each lane would return is its own, which is not the sum of the other targets."""
    rng = np.random.default_rng(9)
    for device in krn.devices():
        width = device.target.warp_size
        threads = width * 2
        x = rng.integers(-1000, 1000, BLOCKS * threads).astype(np.int32)
        out = np.zeros_like(x)
        if width == 1:
            with pytest.raises(TargetError, match=r"warp\.sum") as refused:
                warp_total[device](x, out, launch=Blocks(BLOCKS, threads=threads))
            assert "Instead" in str(refused.value), str(refused.value)
            continue
        warp_total[device](x, out, launch=Blocks(BLOCKS, threads=threads))
        totals = _per_warp(x, width).sum(axis=1, dtype=np.int32)
        expected = np.repeat(totals, width)
        np.testing.assert_array_equal(out, expected, err_msg=str(device.target.arch))


def test_a_warp_vote_reports_any_positive_lane_to_every_lane_on_every_device() -> None:
    for device in krn.devices():
        width = device.target.warp_size
        threads = width * 2
        x = np.full(BLOCKS * threads, -1, np.int32)
        x[3 * width] = 5  # lane 0 of warp 3 of the launch: only that warp has a positive lane
        out = np.zeros(x.size, np.bool_)
        any_positive[device](x, out, launch=Blocks(BLOCKS, threads=threads))
        expected = np.zeros(x.size, np.bool_)
        expected[3 * width : 4 * width] = True
        np.testing.assert_array_equal(out, expected, err_msg=str(device.target.arch))


@kernel
def vote_under_member_mask(x: Vector[T.i32], out: Vector[T.u1]) -> None:
    i = grid.thread_rank()
    members = warp.ballot(x[i] > 0)
    out[i] = warp.any(x[i] > 0, mask=members)


def test_a_vote_under_an_explicit_member_mask_is_refused_by_name_on_a_one_lane_warp() -> None:
    """A member mask names lanes of its warp, and a one-lane warp has none to name, so the CPU refuses the vote by name
    with the way out, where the default mask (every lane of the warp) runs as before."""
    cpu = [device for device in krn.devices() if device.target.warp_size == 1]
    if not cpu:
        pytest.skip("no listed device has a one-lane warp")
    x = np.arange(16, dtype=np.int32) - 4
    with pytest.raises(TargetError, match="partial member mask") as refused:
        vote_under_member_mask[cpu[0]](x, np.zeros(x.size, np.bool_), launch=Blocks(1, threads=x.size))
    assert "Instead" in str(refused.value), str(refused.value)
