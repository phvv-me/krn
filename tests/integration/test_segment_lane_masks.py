"""A warp shuffle whose lane operand differs from lane to lane reads, on each lane, the partner of its own width-8
segment, or the lane's own value when the partner lies outside that segment. The partner is `lane ^ delta` for
shfl_xor, `lane - delta` for shfl_up and `lane + delta` for shfl_down, with delta the lane's own value. Checked on every
device `krn.devices()` lists. A device whose warp is narrower than 8 lanes refuses the width by name, and the test
asserts that refusal instead of skipping it. The C1 folder uses uniform operands only, because this per-lane form is
the case that is wrong on apple_m4 (defect D6 in the cases lane handoff) and, for xor, on the NVIDIA cards (the
butterfly's lower bound).
"""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import CaptureError

WIDTH = 8


@kernel
def xor_by_lane_mask(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_xor(x[i], x[i] & 31, width=8)


@kernel
def up_by_lane_delta(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_up(x[i], x[i] & 31, width=8)


@kernel
def down_by_lane_delta(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_down(x[i], x[i] & 31, width=8)


def partner(mode: str, lane: int, delta: int) -> int:
    return {"xor": lane ^ delta, "up": lane - delta, "down": lane + delta}[mode]


def expected(x: np.ndarray, lanes: int, mode: str) -> np.ndarray:
    """Each thread's result: the input of its partner in its own segment, else its own input."""
    out = np.empty_like(x)
    for thread in range(x.size):
        lane = thread % lanes
        source = partner(mode, lane, int(x[thread]) & 31)
        out[thread] = x[thread - lane + source] if source // WIDTH == lane // WIDTH else x[thread]
    return out


def check(shuffle, mode: str) -> None:
    for device in krn.devices():
        lanes = device.target.warp_size
        if lanes < WIDTH:
            with pytest.raises(CaptureError, match="width"):
                shuffle[device](
                    np.zeros(2 * lanes, np.int32), np.zeros(2 * lanes, np.int32), launch=Blocks(1, threads=2 * lanes)
                )
            continue
        threads = 2 * lanes
        x = np.arange(threads, dtype=np.int32) * 37 + 11
        out = np.zeros(threads, np.int32)
        shuffle[device](x, out, launch=Blocks(1, threads=threads))
        np.testing.assert_array_equal(out, expected(x, lanes, mode), err_msg=f"per-lane {mode} on {device}")


def test_a_per_lane_shfl_xor_mask_reads_the_partner_lane_on_every_device() -> None:
    check(xor_by_lane_mask, "xor")


def test_a_per_lane_shfl_up_and_down_read_the_partner_in_the_segment_on_every_device() -> None:
    check(up_by_lane_delta, "up")
    check(down_by_lane_delta, "down")
