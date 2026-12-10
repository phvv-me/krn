import numpy as np
import pytest

import krn
from krn import Matrix, Tensor, block, kernel
from krn import types as T
from krn.errors import CaptureError

REFUSES: dict[str, str] = {}


@kernel
def transpose_loaded(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[cols, rows] = a[rows, cols].transpose()


@kernel
def transpose_computed(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    doubled = a[rows, cols] * 2.0
    out[cols, rows] = doubled.transpose()


@kernel
def transpose_carried(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32], rounds: T.i32) -> None:
    rows, cols = block.tile(16, 16)
    left, right = a[rows, cols], b[rows, cols]
    for _ in range(rounds):
        left, right = right.transpose() + 1, left.transpose() - 2
    out[rows, cols] = left.transpose() + right


@pytest.mark.hardware
@pytest.mark.parametrize("rounds", [0, 1, 4])
def test_transposed_loop_operands_and_result_read_the_correct_generation(rounds: int) -> None:
    a = np.arange(256, dtype=np.float32).reshape(16, 16)
    b = (3 * a + 7).T.copy()
    left, right = a, b
    for _ in range(rounds):
        left, right = right.T + 1, left.T - 2
    for device in krn.devices():
        out = krn.empty(a.shape, dtype=T.f32, device=device)
        transpose_carried(
            krn.tensor(a, device=device),
            krn.tensor(b, device=device),
            out,
            rounds,
            launch=krn.Blocks(1, threads=device.target.warp_size),
        )
        np.testing.assert_array_equal(out.numpy(), left.T + right, err_msg=device.target.arch)


@kernel
def transpose_rectangular(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    out[cols, rows] = a[rows, cols].transpose()


@kernel
def transpose_rank_three(a: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    rows, cols = block.tile(8, 8)
    tile = a[rows, cols, 0:2]
    out[cols, rows, 0:2] = tile.transpose()


CASES = (
    (transpose_loaded, (16, 24), (8, 8), 1.0),
    (transpose_loaded, (19, 13), (8, 8), 1.0),
    (transpose_rectangular, (19, 13), (8, 16), 1.0),
    (transpose_computed, (16, 24), (8, 8), 2.0),
    (transpose_computed, (19, 13), (8, 8), 2.0),
)


@pytest.mark.parametrize("function, shape, tile, scale", CASES)
def test_transpose_equals_numpy_on_every_device(function, shape, tile, scale) -> None:
    rng = np.random.default_rng(29)
    a = rng.integers(-1000, 1000, shape).astype(np.float32)
    for device in krn.devices():
        with device:
            out = krn.empty((shape[1], shape[0]), dtype=T.f32, device=device)
            blocks = (-(-shape[1] // tile[1]), -(-shape[0] // tile[0]))
            function(krn.tensor(a, device=device), out, launch=krn.Blocks(*blocks))
            np.testing.assert_array_equal(out.numpy(), (scale * a).T, err_msg=f"{function.name} {shape} on {device}")


@kernel
def scan_loaded_8x16(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    out[cols, rows] = a[rows, cols].transpose().cumsum(axis=-1)


@kernel
def scan_computed_8x16(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 16)
    doubled = a[rows, cols] * 2.0
    out[cols, rows] = doubled.transpose().cumsum(axis=-1)


@kernel
def scan_computed_16x8(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 8)
    doubled = a[rows, cols] * 2.0
    out[cols, rows] = doubled.transpose().cumsum(axis=-1)


SCAN_CASES = (
    (scan_loaded_8x16, 8, 16, 1.0),
    (scan_computed_8x16, 8, 16, 2.0),
    (scan_computed_16x8, 16, 8, 2.0),
)


@pytest.mark.parametrize("function, tile_rows, tile_cols, scale", SCAN_CASES)
def test_transpose_then_scan_along_the_new_row_axis_equals_numpy_on_every_device(
    function, tile_rows, tile_cols, scale
) -> None:
    rng = np.random.default_rng(31)
    a = rng.integers(-4, 5, (2 * tile_rows, 3 * tile_cols)).astype(np.float32)
    want = np.zeros((a.shape[1], a.shape[0]), np.float32)
    for i in range(2):
        for j in range(3):
            block_values = a[i * tile_rows : (i + 1) * tile_rows, j * tile_cols : (j + 1) * tile_cols] * scale
            want[j * tile_cols : (j + 1) * tile_cols, i * tile_rows : (i + 1) * tile_rows] = np.cumsum(
                block_values.T, 1
            )
    for device in krn.devices():
        with device:
            out = krn.empty((a.shape[1], a.shape[0]), dtype=T.f32, device=device)
            launch = krn.Blocks(3, 2, threads=32)
            if (refusal := REFUSES.get(device.target.arch)) is not None:
                with pytest.raises(CaptureError, match=refusal):
                    function(krn.tensor(a, device=device), out, launch=launch)
                continue
            function(krn.tensor(a, device=device), out, launch=launch)
            np.testing.assert_array_equal(out.numpy(), want, err_msg=f"{function.name} on {device}")


def test_transpose_refuses_a_rank_three_tile_by_name_at_capture() -> None:
    a = np.zeros((8, 8, 2), np.float32)
    with pytest.raises(CaptureError, match="needs a rank-2 tile"):
        transpose_rank_three(a, np.zeros((8, 8, 2), np.float32))
