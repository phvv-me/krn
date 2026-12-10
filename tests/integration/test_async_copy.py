import numpy as np

import krn
from krn import Blocks, Vector, block, grid, kernel, shared_array
from krn import types as T
from krn.lang.nv import acopy

THREADS = 8
BLOCKS = 4


@kernel
def copy_through_shared(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    tile = shared_array(T.f32, 8)
    i = grid.thread_rank()
    t = block.thread_rank()
    acopy.copy(tile[t], x[i], 1)
    acopy.commit()
    acopy.wait(0)
    block.sync()
    out[i] = tile[t]


def test_an_async_copy_into_shared_memory_reproduces_its_values_on_every_device() -> None:
    x = np.arange(BLOCKS * THREADS, dtype=np.float32) * 0.25 - 3.0
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            copy_through_shared(x, out, launch=Blocks(BLOCKS, threads=THREADS))
            np.testing.assert_array_equal(out, x, err_msg=str(device.target.arch))
