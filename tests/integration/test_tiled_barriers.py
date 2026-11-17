"""A barrier in a tiled kernel on every device `krn.devices()` lists. A `block.sync` under a branch that some threads of
the block skip is refused at capture by name, since the other threads would wait for it forever; the same barrier under
a branch every block takes alike is admitted, and the tiles it guards copy exactly."""

import re
from functools import partial

import numpy as np
import pytest

import krn
from krn import Matrix, Tiles, block, kernel, thread
from krn import types as T
from krn.errors import CaptureError
from tests.helpers.named_refusals import ran


@kernel
def copy_tile_past_thread_sync(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    tile = x[rows, cols]
    if thread.index().x == 0:
        block.sync()
    out[rows, cols] = tile


@kernel
def copy_tile_past_block_sync(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    tile = x[rows, cols]
    if block.index().x == 0:
        block.sync()
    out[rows, cols] = tile


def test_a_block_sync_under_a_thread_branch_in_a_tiled_kernel_is_refused_by_name_on_every_device() -> None:
    x = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=rf"`{re.escape('block.sync')}` joins a barrier or a collective"):
            copy_tile_past_thread_sync[device](x, np.zeros_like(x), launch=Tiles(x.shape, (8, 8)))


def test_a_block_sync_under_a_block_uniform_branch_in_a_tiled_kernel_copies_exactly_on_every_device() -> None:
    x = np.random.default_rng(3).standard_normal((32, 32)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        if ran(device, partial(copy_tile_past_block_sync[device], x, out, launch=Tiles(x.shape, (8, 8)))):
            np.testing.assert_array_equal(out, x)
