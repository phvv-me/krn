"""A warp shuffle reads the lane its source names. A source past the warp is taken modulo the warp width, as CUDA takes
it, on every device `krn.devices()` lists: a constant source, a source computed from the lane, and the butterfly partner
within the warp. Each lane's value is checked against NumPy with the source lane computed here."""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import CaptureError, TargetError


@kernel
def shuffle_constant(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl(x[i], 40)


@kernel
def shuffle_lane_plus_40(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl(x[i], warp.lane() + 40)


@kernel
def shuffle_lane_plus_32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl(x[i], warp.lane() + 32)


@kernel
def shuffle_lane_xor_1(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl(x[i], warp.lane() ^ 1)


SEGMENT = 8  # the width of the sub-warp segments of the cases below, which a warp of 8 lanes or more holds


@kernel
def shuffle_segment_source(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl(x[i], warp.lane() + 13, width=8)


@kernel
def shuffle_segment_down(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_down(x[i], 3, width=8)


@kernel
def shuffle_segment_up(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_up(x[i], 2, width=8)


SEGMENT_CASES = {
    "source lane + 13": shuffle_segment_source,
    "down 3": shuffle_segment_down,
    "up 2": shuffle_segment_up,
}


def _segment_source(name: str, lane: np.ndarray) -> np.ndarray:
    """The index each lane reads, relative to its own index, within its segment of SEGMENT lanes: a source past the
    segment is taken modulo the segment for an indexed read, and a delta that leaves the segment reads the lane's own
    value (CUDA's rule, which the printer keeps)."""
    own = np.arange(lane.size)
    within = lane % SEGMENT
    if name == "source lane + 13":
        return own - within + (lane + 13) % SEGMENT
    if name == "down 3":
        return np.where(within + 3 < SEGMENT, own + 3, own)
    return np.where(within - 2 >= 0, own - 2, own)


@pytest.mark.parametrize("name", list(SEGMENT_CASES))
def test_a_segment_shuffle_of_width_eight_reads_inside_its_segment_on_every_device(name: str) -> None:
    entry = SEGMENT_CASES[name]
    for device in krn.devices():
        width = device.target.warp_size
        threads = 2 * width
        x = np.arange(1, threads + 1, dtype=np.float32)
        out = np.zeros(threads, np.float32)
        if width >= SEGMENT:
            entry[device](x, out, launch=Blocks(1, threads=threads))
            want = x[_segment_source(name, np.arange(threads) % width)]
            np.testing.assert_array_equal(out, want, err_msg=f"{name} on {device}")
        else:  # a warp narrower than the segment cannot hold it: the launch is refused by name, and never runs
            with pytest.raises((CaptureError, TargetError), match="width"):
                entry[device](x, out, launch=Blocks(1, threads=threads))


SOURCES = {
    "constant 40": (shuffle_constant, lambda lane, width: np.full(lane.shape, 40) % width),
    "lane + 40": (shuffle_lane_plus_40, lambda lane, width: (lane + 40) % width),
    "lane + 32": (shuffle_lane_plus_32, lambda lane, width: (lane + 32) % width),
    "lane ^ 1": (shuffle_lane_xor_1, lambda lane, width: (lane ^ 1) % width),
}


@pytest.mark.parametrize("name", list(SOURCES))
def test_a_shuffle_source_is_taken_modulo_the_warp_width_on_every_device(name: str) -> None:
    entry, source = SOURCES[name]
    for device in krn.devices():
        width = device.target.warp_size
        threads = 2 * width
        x = np.arange(1, threads + 1, dtype=np.float32)
        out = np.zeros(threads, np.float32)
        entry[device](x, out, launch=Blocks(1, threads=threads))
        lanes = np.arange(threads) % width
        base = np.arange(threads) - lanes
        want = x[base + source(lanes, width)]
        np.testing.assert_array_equal(out, want, err_msg=f"{name} on {device}")
