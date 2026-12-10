import numpy as np
import pytest

import krn
from krn import Blocks, Vector, block, grid, kernel, shared_array, thread
from krn import types as T
from krn.errors import CaptureError

THREADS = 256
BLOCKS = 3


@kernel
def scan_block(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    s = shared_array(T.i32, 256)
    t = thread.index().x
    s[t] = x[grid.thread_rank()]
    block.sync()
    for step in range(8):
        offset = 1 << step
        if t >= offset:  # noqa: SIM108 the load stays in the arm that runs; t - offset wraps for lanes below offset
            add = s[t - offset]
        else:
            add = T.i32(0)
        block.sync()
        s[t] += add
        block.sync()
    out[grid.thread_rank()] = s[t]


@kernel
def scan_block_missing_barrier(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    s = shared_array(T.i32, 256)
    t = thread.index().x
    s[t] = x[grid.thread_rank()]
    block.sync()
    for step in range(8):
        offset = 1 << step
        if t >= offset:  # noqa: SIM108 the load stays in the arm that runs; t - offset wraps for lanes below offset
            add = s[t - offset]
        else:
            add = T.i32(0)
        s[t] += add
        block.sync()
    out[grid.thread_rank()] = s[t]


def test_the_block_scan_is_exact_against_a_serial_scan_on_every_device() -> None:
    x = np.random.default_rng(5).integers(-1000, 1000, size=BLOCKS * THREADS, dtype=np.int32)
    want = np.cumsum(x.reshape(BLOCKS, THREADS), axis=1, dtype=np.int32).reshape(-1)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            scan_block(x, out, launch=Blocks(BLOCKS, threads=THREADS))
            np.testing.assert_array_equal(out, want, err_msg=str(device.target.arch))


def test_a_scan_with_the_barrier_between_read_and_store_missing_is_refused_at_capture_on_every_device() -> None:
    x = np.zeros(BLOCKS * THREADS, dtype=np.int32)
    refusal = r"buffer 's' is refilled before its readers passed a barrier; barrier first.*add block\.sync\(\)"
    for device in krn.devices():
        with device, pytest.raises(CaptureError, match=refusal):
            scan_block_missing_barrier(x, np.zeros_like(x), launch=Blocks(BLOCKS, threads=THREADS))
