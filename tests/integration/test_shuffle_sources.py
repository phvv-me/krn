import ml_dtypes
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


SEGMENT = 8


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
        with device:
            width = device.target.warp_size
            threads = 2 * width
            x = np.arange(1, threads + 1, dtype=np.float32)
            out = np.zeros(threads, np.float32)
            if width >= SEGMENT:
                entry(x, out, launch=Blocks(1, threads=threads))
                want = x[_segment_source(name, np.arange(threads) % width)]
                np.testing.assert_array_equal(out, want, err_msg=f"{name} on {device}")
            else:
                with pytest.raises((CaptureError, TargetError), match="width"):
                    entry(x, out, launch=Blocks(1, threads=threads))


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
        with device:
            width = device.target.warp_size
            threads = 2 * width
            x = np.arange(1, threads + 1, dtype=np.float32)
            out = np.zeros(threads, np.float32)
            entry(x, out, launch=Blocks(1, threads=threads))
            lanes = np.arange(threads) % width
            base = np.arange(threads) - lanes
            want = x[base + source(lanes, width)]
            np.testing.assert_array_equal(out, want, err_msg=f"{name} on {device}")


NARROW = {"f4e2m1": (T.f4e2m1, ml_dtypes.float4_e2m1fn, 16), "f6e2m3": (T.f6e2m3, ml_dtypes.float6_e2m3fn, 64)}


@kernel
def shuffle_codes_lane_xor_1(x, out) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl(x[i], warp.lane() ^ 1)


@pytest.mark.parametrize("name", list(NARROW))
def test_a_shuffle_moves_a_float_narrower_than_a_byte_as_its_code_on_every_device(name: str) -> None:
    dtype, host, codes = NARROW[name]
    for device in krn.devices():
        with device:
            width = device.target.warp_size
            threads = 2 * width
            stored = (np.arange(threads) * 5 % codes).astype(np.uint8)
            out = krn.empty((threads,), dtype=dtype, device=device)
            shuffle_codes_lane_xor_1(
                krn.tensor(stored.view(host), device=device), out, launch=Blocks(1, threads=threads)
            )
            lanes = np.arange(threads) % width
            want = stored[np.arange(threads) - lanes + (lanes ^ 1) % width]
            np.testing.assert_array_equal(np.asarray(out.numpy()).view(np.uint8), want, err_msg=f"{name} on {device}")
