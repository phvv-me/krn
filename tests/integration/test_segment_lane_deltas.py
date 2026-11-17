"""A warp shift whose delta differs from lane to lane reads, on each lane, the lane `lane - delta` (up) or
`lane + delta` (down) of its own width-8 segment, or the lane's own value when that lane lies outside the segment.
Checked on every device `krn.devices()` lists. A device whose warp is narrower than 8 lanes refuses the width by name,
and the test asserts that refusal. This is the shift half of the per-lane operand family whose xor form is
test_segment_lane_masks.py (defect D6, routed to tile): the same per-lane operand, read as a delta, is what CUDA defines
per lane."""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import CaptureError

WIDTH = 8


@kernel
def up_by_lane_delta(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_up(x[i], x[i] & 31, width=8)


@kernel
def down_by_lane_delta(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_down(x[i], x[i] & 31, width=8)


def expected(x: np.ndarray, lanes: int, direction: int) -> np.ndarray:
    """Each thread's result: the input of its partner `lane + direction * delta` in its segment, else its own input."""
    out = np.empty_like(x)
    for thread in range(x.size):
        lane = thread % lanes
        partner = lane + direction * (int(x[thread]) & 31)
        base = lane // WIDTH * WIDTH
        out[thread] = x[thread - lane + partner] if base <= partner < base + WIDTH else x[thread]
    return out


def _check(kernel_fn, name: str, direction: int) -> None:
    for device in krn.devices():
        lanes = device.target.warp_size
        if lanes < WIDTH:
            with pytest.raises(CaptureError, match="width"):
                kernel_fn[device](
                    np.zeros(2 * lanes, np.int32), np.zeros(2 * lanes, np.int32), launch=Blocks(1, threads=2 * lanes)
                )
            continue
        threads = 2 * lanes
        x = np.arange(threads, dtype=np.int32) * 37 + 11
        out = np.zeros(threads, np.int32)
        kernel_fn[device](x, out, launch=Blocks(1, threads=threads))
        np.testing.assert_array_equal(out, expected(x, lanes, direction), err_msg=f"{name} on {device}")


def test_a_per_lane_shfl_up_delta_reads_the_lane_below_on_every_device() -> None:
    _check(up_by_lane_delta, "shfl_up", -1)


def test_a_per_lane_shfl_down_delta_reads_the_lane_above_on_every_device() -> None:
    _check(down_by_lane_delta, "shfl_down", +1)
