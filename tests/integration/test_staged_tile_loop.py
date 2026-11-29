import numpy as np
import pytest

import krn
from krn import AUTO, Feature, Matrix, Tiles, block, kernel, pipelined, zeros
from krn import types as T
from krn.errors import TargetError

ROWS = 64


@kernel
def row_sums(a: Matrix[T.i32], out: Matrix[T.i32], stages: int) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=stages):
        acc += a[rows, ks]
    out[rows, cols] = acc


@kernel
def row_sums_auto(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=AUTO):
        acc += a[rows, ks]
    out[rows, cols] = acc


@pytest.mark.parametrize("steps", [1, 11, 128])
def test_a_staged_tile_loop_with_no_product_sums_as_the_plain_loop_at_every_stage_count(steps: int) -> None:
    """The tiles of a staged loop that feeds no matrix product are read ahead in each thread's registers: every stage
    count gives the sums of the loop taken one step at a time, the steps past the last whole pass included (11 steps
    leave some at every count), and a device without asynchronous copies refuses an explicit count by name."""
    values = np.random.default_rng(steps).integers(-1000, 1000, (ROWS, 8 * steps)).astype(np.int32)
    want = values.reshape(ROWS, steps, 8).sum(axis=1)
    launch = Tiles((ROWS, 8), (8, 8))
    for device in krn.devices():
        a = krn.tensor(values, device=device)
        out = krn.zeros((ROWS, 8), dtype=T.i32, device=device)
        row_sums_auto[device](a, out, launch=launch)
        np.testing.assert_array_equal(out.numpy(), want, err_msg=f"stages=AUTO on {device}")
        for stages in (2, 3, 4, 8):
            out = krn.zeros((ROWS, 8), dtype=T.i32, device=device)
            if not device.target.has(Feature.ASYNC_COPY):
                with pytest.raises(TargetError, match="ASYNC_COPY"):
                    row_sums[device](a, out, stages, launch=launch)
                continue
            row_sums[device](a, out, stages, launch=launch)
            np.testing.assert_array_equal(out.numpy(), want, err_msg=f"stages={stages} on {device}")
