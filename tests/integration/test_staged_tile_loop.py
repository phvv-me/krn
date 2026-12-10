import numpy as np
import pytest

import krn
from krn import Matrix, Tiles, block, kernel, pipelined, zeros
from krn import types as T
from krn.errors import CaptureError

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
    for ks in pipelined(a.shape[1], 8):
        acc += a[rows, ks]
    out[rows, cols] = acc


@pytest.mark.parametrize("steps", [1, 11, 128])
def test_a_staged_tile_loop_with_no_product_sums_as_the_plain_loop_at_every_stage_count(steps: int) -> None:
    """The tiles of a staged loop that feeds no matrix product are read ahead in each thread's registers, on every
    device: every stage count gives the sums of the loop taken one step at a time, the steps past the last whole pass
    included (11 steps leave some at every count)."""
    values = np.random.default_rng(steps).integers(-1000, 1000, (ROWS, 8 * steps)).astype(np.int32)
    want = values.reshape(ROWS, steps, 8).sum(axis=1)
    launch = Tiles((ROWS, 8), (8, 8))
    for device in krn.devices():
        with device:
            a = krn.tensor(values, device=device)
            out = krn.zeros((ROWS, 8), dtype=T.i32, device=device)
            row_sums_auto(a, out, launch=launch)
            np.testing.assert_array_equal(out.numpy(), want, err_msg=f"stages left out on {device}")
            for stages in (1, 2, 3, 4, 8, 32):
                out = krn.zeros((ROWS, 8), dtype=T.i32, device=device)
                row_sums(a, out, stages, launch=launch)
                np.testing.assert_array_equal(out.numpy(), want, err_msg=f"stages={stages} on {device}")
            with pytest.raises(CaptureError, match="write at most 32"):
                row_sums(a, out, 33, launch=launch)


@pytest.mark.hardware
@pytest.mark.parametrize(("rows", "cols"), [(1, 8), (8, 128), (10, 136)])
def test_triton_pipeline_sums_partial_row_and_column_tiles_on_cuda(rows: int, cols: int) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("the Triton pipeline comparison requires CUDA")
    pytest.importorskip("triton")
    from tests.bench.M1_async_copy_pipeline._triton import row_sums as triton_sums

    values = np.random.default_rng(37).uniform(-8, 13, (rows, cols)).astype(np.float32)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        a = torch.as_tensor(values, dtype=dtype, device="cuda")
        rounded = np.floor(a.float().cpu().numpy()).astype(np.int64)
        expected = rounded.reshape(rows, -1, 8).sum(axis=1)
        for stages in (2, 3):
            np.testing.assert_array_equal(triton_sums(a, stages).cpu().numpy(), expected)
