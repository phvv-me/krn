"""Pooling windows of the block templates against torch.nn.functional on every device `krn.devices()` lists.

Max, mean and sum pooling over one, two and three dimensions, with padding, ceil mode, a stride and a dilation. Every
window fits its extent after an explicit pad, so the exact-fit rule holds; a window that does not fit is refused before
launch, naming the axis.

Max pooling is exact. Mean and sum match torch to float32 rounding. A mean over a ceil-mode window divides by the
elements inside the input and its padding, as torch's `count_include_pad` does: the sum over the padded window divided
by the count of its in-bounds elements, which is the same window over a tile of ones. The inputs are finite."""

import numpy as np
import pytest

import krn
from krn import Const, Matrix, Tensor, Tiles, Vector, block, kernel, math, struct
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError

torch = pytest.importorskip("torch", reason="the pooling oracle is torch; the card environments have no torch")
F = pytest.importorskip(
    "torch.nn.functional", reason="the pooling oracle is torch; the card environments have no torch"
)


@struct
class Plane:
    rows: Const[int] = 9
    cols: Const[int] = 9


@struct
class Line:
    n: Const[int] = 11


@struct
class Cube:
    depth: Const[int] = 3
    rows: Const[int] = 5
    cols: Const[int] = 5


@struct
class Block:
    depth: Const[int] = 4
    rows: Const[int] = 4
    cols: Const[int] = 4


@kernel
def max_ceil_1d(t: Line, x: Vector[T.f32], out: Vector[T.f32]) -> None:
    o = block.tile(6)
    i = block.tile(t.n)
    out[o] = x[i].pad[0, 1](-math.inf).max[2]()


@kernel
def max_ceil_2d(t: Plane, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    r, c = block.tile(5, 5)
    ir, ic = block.tile(t.rows, t.cols)
    out[r, c] = x[ir, ic].pad[0, 1](-math.inf).max[2, 2]()


@kernel
def max_stride_dilation_2d(t: Plane, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    r, c = block.tile(3, 3)
    ir, ic = block.tile(t.rows, t.cols)
    out[r, c] = x[ir, ic].max[3, 3](step=2, dilation=2)


@kernel
def max_ceil_3d(t: Cube, x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    r, c = block.tile(3, 3)
    ir, ic = block.tile(t.rows, t.cols)
    out[0:2, r, c] = x[0 : t.depth, ir, ic].pad[0, 1](-math.inf).max[2, 2, 2]()


@kernel
def mean_padded_2d(t: Plane, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    r, c = block.tile(5, 5)
    ir, ic = block.tile(t.rows, t.cols)
    out[r, c] = x[ir, ic].pad[1, 1](0.0).mean[3, 3](step=2)


@kernel
def mean_ceil_2d(t: Plane, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    r, c = block.tile(5, 5)
    ir, ic = block.tile(t.rows, t.cols)
    tile = x[ir, ic]
    out[r, c] = tile.pad[0, 1](0.0).sum[2, 2]() / (tile * 0.0 + 1.0).pad[0, 1](0.0).sum[2, 2]()


@kernel
def sum_ceil_2d(t: Plane, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    r, c = block.tile(5, 5)
    ir, ic = block.tile(t.rows, t.cols)
    out[r, c] = x[ir, ic].pad[0, 1](0.0).sum[2, 2]()


@kernel
def mean_3d(t: Block, x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    r, c = block.tile(2, 2)
    ir, ic = block.tile(t.rows, t.cols)
    out[0:2, r, c] = x[0 : t.depth, ir, ic].mean[2, 2, 2]()


@kernel
def window_fits_nothing(t: Plane, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    r, c = block.tile(4, 4)
    ir, ic = block.tile(t.rows, t.cols)
    out[r, c] = x[ir, ic].max[2, 2]()


def _torch(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.astype(np.float32))


def test_max_pooling_matches_torch_over_one_two_and_three_dimensions_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    rng = np.random.default_rng(5)
    line = rng.standard_normal(11).astype(np.float32)
    plane = rng.standard_normal((9, 9)).astype(np.float32)
    cube = rng.standard_normal((3, 5, 5)).astype(np.float32)
    want_line = F.max_pool1d(_torch(line)[None, None], 2, 2, ceil_mode=True)[0, 0].numpy()
    want_plane = F.max_pool2d(_torch(plane)[None, None], 2, 2, ceil_mode=True)[0, 0].numpy()
    want_stride = F.max_pool2d(_torch(plane)[None, None], 3, 2, dilation=2)[0, 0].numpy()
    want_cube = F.max_pool3d(_torch(cube)[None, None], 2, 2, ceil_mode=True)[0, 0].numpy()
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros(6, np.float32)
        max_ceil_1d[device](Line(), line, out, launch=Tiles(line.shape, (11,)))
        np.testing.assert_array_equal(out, want_line, err_msg=f"1d ceil on {device}")
        out = np.zeros((5, 5), np.float32)
        max_ceil_2d[device](Plane(), plane, out, launch=Tiles(plane.shape, (9, 9)))
        np.testing.assert_array_equal(out, want_plane, err_msg=f"2d ceil on {device}")
        out = np.zeros((3, 3), np.float32)
        max_stride_dilation_2d[device](Plane(), plane, out, launch=Tiles(plane.shape, (9, 9)))
        np.testing.assert_array_equal(out, want_stride, err_msg=f"2d step and dilation on {device}")
        out = np.zeros((2, 3, 3), np.float32)
        max_ceil_3d[device](Cube(), cube, out, launch=Tiles(cube.shape, (3, 5, 5)))
        np.testing.assert_array_equal(out, want_cube, err_msg=f"3d ceil on {device}")


def test_mean_and_sum_pooling_match_torch_with_padding_and_ceil_mode_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    plane = np.random.default_rng(7).standard_normal((9, 9)).astype(np.float32)
    cube = np.random.default_rng(9).standard_normal((4, 4, 4)).astype(np.float32)
    padded = F.pad(_torch(plane), (0, 1, 0, 1))
    want_padded_mean = F.avg_pool2d(_torch(plane)[None, None], 3, 2, padding=1)[0, 0].numpy()
    want_ceil_mean = F.avg_pool2d(_torch(plane)[None, None], 2, 2, ceil_mode=True, count_include_pad=True)
    want_sum = F.avg_pool2d(padded[None, None], 2, 2)[0, 0].numpy() * 4
    want_cube = F.avg_pool3d(_torch(cube)[None, None], 2)[0, 0].numpy()
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 5), np.float32)
        mean_padded_2d[device](Plane(), plane, out, launch=Tiles(plane.shape, (9, 9)))
        np.testing.assert_allclose(out, want_padded_mean, rtol=1e-5, atol=1e-6, err_msg=f"padded mean {device}")
        mean_ceil_2d[device](Plane(), plane, out, launch=Tiles(plane.shape, (9, 9)))
        np.testing.assert_allclose(out, want_ceil_mean[0, 0].numpy(), rtol=1e-5, atol=1e-6, err_msg=f"ceil {device}")
        sum_ceil_2d[device](Plane(), plane, out, launch=Tiles(plane.shape, (9, 9)))
        np.testing.assert_allclose(out, want_sum, rtol=1e-5, atol=1e-5, err_msg=f"ceil sum {device}")
        out = np.zeros((2, 2, 2), np.float32)
        mean_3d[device](Block(), cube, out, launch=Tiles(cube.shape, (4, 4, 4)))
        np.testing.assert_allclose(out, want_cube, rtol=1e-5, atol=1e-6, err_msg=f"3d mean {device}")


def test_a_window_that_does_not_fit_the_extent_is_refused_before_launch_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="2 does not divide 9 on axis 0"):
            capture(window_fits_nothing, target=device.target)
