"""The asynchronous copy calls on every device `krn.devices()` lists: a copy into block-shared memory, a commit and a
wait, then a barrier, reproduce the copied values exactly. The catalog's `async_copy` rows are lowered on every listed
vendor, and this test runs them on each."""

import numpy as np

import krn
from krn import Blocks, Vector, block, grid, kernel, shared_array
from krn import types as T
from krn.lang.nv import async_copy

THREADS = 8
BLOCKS = 4


@kernel
def copy_through_shared(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    tile = shared_array(T.f32, 8)
    i = grid.thread_rank()
    t = block.thread_rank()
    async_copy.copy(tile[t], x[i], 1)
    async_copy.commit()
    async_copy.wait(0)
    block.sync()
    out[i] = tile[t]


def test_an_async_copy_into_shared_memory_reproduces_its_values_on_every_device() -> None:
    x = np.arange(BLOCKS * THREADS, dtype=np.float32) * 0.25 - 3.0
    for device in krn.devices():
        out = np.zeros_like(x)
        copy_through_shared[device](x, out, launch=Blocks(BLOCKS, threads=THREADS))
        np.testing.assert_array_equal(out, x, err_msg=str(device.target.arch))
