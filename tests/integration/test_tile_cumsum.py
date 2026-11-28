"""`Tile.cumsum` on every device `krn.devices()` lists: the running sum of each row of a rank-2 tile equals NumPy.

A row that fits a warp register (a power of two up to 32 that divides it) is one tile scan of its lanes; a row of 32k
elements spans k registers and carries its sum across them. Integers are exact; floats match within a bound, and under
reproducibility=portable a float sum is admitted where its add row holds and refused by name elsewhere. A target whose
warp has fewer than 32 lanes computes it as well, and so do rows that do not align to a register layout; a target
that cannot take a case yet is listed in `REFUSES` with the name of its refusal. Ranks other than two and axes other
than 0 and 1 are refused by name at capture.
"""

import numpy as np
import pytest

import krn
from krn import Matrix, Tensor, block, kernel
from krn import types as T
from krn.compiler.capture import canonical_refusal
from krn.compiler.dtypes import F32
from krn.errors import CaptureError, TargetError

REFUSES: dict[str, str] = {}  # the arch of each target that cannot take a case yet, with the name its refusal gives


@kernel
def f32_w1(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(32, 1)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def f32_w2(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 2)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def f32_w8(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def f32_w8_exclusive(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].cumsum(axis=1, exclusive=True)


@kernel
def f32_w16_exclusive(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(2, 16)
    out[rows, cols] = a[rows, cols].cumsum(axis=1, exclusive=True)


@kernel
def f32_w32(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def f32_w64(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 64)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def f32_w64_exclusive(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(2, 64)
    out[rows, cols] = a[rows, cols].cumsum(axis=1, exclusive=True)


@kernel
def f32_w96(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 96)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def f32_columns16(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 4)  # a column scan spans the tile's rows, so the tile holds the whole column
    out[rows, cols] = a[rows, cols].cumsum(axis=0)


@kernel
def f32_columns16_computed(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 4)
    doubled = a[rows, cols] * 2.0
    out[rows, cols] = doubled.cumsum(axis=0)


@kernel
def f32_columns32_exclusive(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(32, 1)  # ragged: the column of 19 rows sits in a tile of 32, its tail past the edge
    out[rows, cols] = a[rows, cols].cumsum(axis=0, exclusive=True)


@kernel
def f32_columns64(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(64, 1)
    out[rows, cols] = a[rows, cols].cumsum(axis=0)


@kernel
def i32_columns16(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(16, 4)
    out[rows, cols] = a[rows, cols].cumsum(axis=0)


@kernel
def i32_w8(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def i32_w8_exclusive(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].cumsum(axis=1, exclusive=True)


@kernel
def i32_w64(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(1, 64)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def i32_w64_exclusive(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(2, 64)
    out[rows, cols] = a[rows, cols].cumsum(axis=1, exclusive=True)


@kernel
def f32_w13(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(3, 13)
    out[rows, cols] = a[rows, cols].cumsum(axis=1)


@kernel
def f32_rank_three(a: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    rows, cols = block.tile(4, 8)
    tile = a[rows, 0:2, cols]
    out[rows, 0:2, cols] = tile.cumsum(axis=1)


@kernel
def f32_axis_two(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].cumsum(axis=2)


# (kernel, dtype, tensor shape, tile shape of the kernel, reference axis, exclusive)
CASES = (
    (f32_w1, T.f32, (64, 1), (32, 1), 1, False),
    (f32_w2, T.f32, (32, 2), (16, 2), 1, False),
    (f32_w8, T.f32, (16, 8), (4, 8), 1, False),
    (f32_w8_exclusive, T.f32, (16, 8), (4, 8), 1, True),
    (f32_w16_exclusive, T.f32, (19, 13), (2, 16), 1, True),
    (f32_w32, T.f32, (8, 32), (1, 32), 1, False),
    (f32_w64, T.f32, (8, 64), (1, 64), 1, False),
    (f32_w64_exclusive, T.f32, (8, 64), (2, 64), 1, True),
    (f32_w96, T.f32, (4, 96), (1, 96), 1, False),
    (i32_w8, T.i32, (16, 8), (4, 8), 1, False),
    (i32_w8_exclusive, T.i32, (16, 8), (4, 8), 1, True),
    (i32_w64, T.i32, (8, 64), (1, 64), 1, False),
    (i32_w64_exclusive, T.i32, (8, 64), (2, 64), 1, True),
    (f32_columns16, T.f32, (16, 8), (16, 4), 0, False),
    (f32_columns32_exclusive, T.f32, (19, 13), (32, 1), 0, True),
    (f32_columns64, T.f32, (64, 8), (64, 1), 0, False),
    (i32_columns16, T.i32, (16, 8), (16, 4), 0, False),
)


def reference(values: np.ndarray, axis: int, exclusive: bool) -> np.ndarray:
    inclusive = np.cumsum(values, axis=axis, dtype=values.dtype)
    return inclusive - values if exclusive else inclusive


@pytest.mark.parametrize(("function", "dtype", "shape", "tile", "axis", "exclusive"), CASES, ids=lambda case: str(case))
def test_cumsum_matches_numpy_on_every_device(
    function: krn.Kernel,
    dtype: type[T.Scalar],
    shape: tuple[int, int],
    tile: tuple[int, int],
    axis: int,
    exclusive: bool,
) -> None:
    rng = np.random.default_rng(481)
    for device in krn.devices():
        if dtype is T.i32:
            values = rng.integers(-50, 50, shape).astype(np.int32)
        else:
            values = (rng.standard_normal(shape) * 10).astype(np.float32)
        out = krn.empty(shape, dtype=dtype, device=device)
        blocks = (-(-shape[1] // tile[1]), -(-shape[0] // tile[0]))
        launch = krn.Blocks(*blocks, threads=32)
        if (refusal := REFUSES.get(device.target.arch)) is not None:
            with pytest.raises((CaptureError, TargetError), match=refusal):
                function[device](krn.tensor(values, device=device), out, launch=launch)
            continue
        function[device](krn.tensor(values, device=device), out, launch=launch)
        want = reference(values, axis, exclusive)
        if dtype is T.i32:
            np.testing.assert_array_equal(out.numpy(), want, err_msg=f"{function.name} on {device}")
        else:
            bound = 1e-5 * np.max(np.abs(np.cumsum(np.abs(values), axis=axis)))
            np.testing.assert_allclose(out.numpy(), want, rtol=1e-5, atol=bound, err_msg=f"{function.name} on {device}")


def test_portable_float_cumsum_is_admitted_where_the_add_row_holds_and_refused_by_name_elsewhere() -> None:
    rng = np.random.default_rng(482)
    values = (rng.standard_normal((16, 8)) * 10).astype(np.float32)
    for device in krn.devices():
        if device.target.warp_size != 32:
            continue
        portable = krn.Portable(targets=(device.target.arch,), dtypes=(T.f32,))
        if canonical_refusal(device.target, F32, "cg.plus") is not None:
            with (
                krn.configure(reproducibility=krn.Reproducibility.PORTABLE, portable=portable),
                pytest.raises((CaptureError, TargetError), match="reproducibility=portable"),
            ):
                f32_w8[device](
                    krn.tensor(values, device=device),
                    krn.empty((16, 8), dtype=T.f32, device=device),
                    launch=krn.Blocks(1, 4, threads=32),
                )
            continue
        out = krn.empty((16, 8), dtype=T.f32, device=device)
        with krn.configure(reproducibility=krn.Reproducibility.PORTABLE, portable=portable):
            f32_w8[device](krn.tensor(values, device=device), out, launch=krn.Blocks(1, 4, threads=32))
        bound = 1e-5 * np.max(np.abs(np.cumsum(np.abs(values), axis=1)))
        np.testing.assert_allclose(out.numpy(), np.cumsum(values, axis=1), rtol=1e-5, atol=bound)


@pytest.mark.parametrize(
    ("function", "scale"), [(f32_columns16, 1.0), (f32_columns16_computed, 2.0)], ids=["loaded", "computed"]
)
def test_a_column_scan_under_portable_is_admitted_where_the_add_row_holds_and_refused_by_name_elsewhere(
    function: krn.Kernel, scale: float
) -> None:
    rng = np.random.default_rng(483)
    values = (rng.standard_normal((16, 8)) * 10).astype(np.float32)
    for device in krn.devices():
        if (refusal := REFUSES.get(device.target.arch)) is not None:
            with pytest.raises((CaptureError, TargetError), match=refusal):
                function[device](
                    krn.tensor(values, device=device),
                    krn.empty((16, 8), dtype=T.f32, device=device),
                    launch=krn.Blocks(2, 1, threads=32),
                )
            continue
        portable = krn.Portable(targets=(device.target.arch,), dtypes=(T.f32,))
        if canonical_refusal(device.target, F32, "cg.plus") is not None:
            with (
                krn.configure(reproducibility=krn.Reproducibility.PORTABLE, portable=portable),
                pytest.raises((CaptureError, TargetError), match="reproducibility=portable"),
            ):
                function[device](
                    krn.tensor(values, device=device),
                    krn.empty((16, 8), dtype=T.f32, device=device),
                    launch=krn.Blocks(2, 1, threads=32),
                )
            continue
        out = krn.empty((16, 8), dtype=T.f32, device=device)
        with krn.configure(reproducibility=krn.Reproducibility.PORTABLE, portable=portable):
            function[device](krn.tensor(values, device=device), out, launch=krn.Blocks(2, 1, threads=32))
        scaled = scale * values
        bound = 1e-5 * np.max(np.abs(np.cumsum(np.abs(scaled), axis=0)))
        np.testing.assert_allclose(
            out.numpy(), np.cumsum(scaled, axis=0), rtol=1e-5, atol=bound, err_msg=f"{function.name} on {device}"
        )


def test_a_row_that_does_not_align_to_a_register_layout_matches_numpy_on_every_device() -> None:
    rng = np.random.default_rng(484)
    values = (rng.standard_normal((3, 13)) * 10).astype(np.float32)
    for device in krn.devices():
        out = krn.empty(values.shape, dtype=T.f32, device=device)
        launch = krn.Blocks(1, threads=39)
        if (refusal := REFUSES.get(device.target.arch)) is not None:
            with pytest.raises((CaptureError, TargetError), match=refusal):
                f32_w13[device](krn.tensor(values, device=device), out, launch=launch)
            continue
        f32_w13[device](krn.tensor(values, device=device), out, launch=launch)
        bound = 1e-5 * np.max(np.abs(np.cumsum(np.abs(values), axis=1)))
        np.testing.assert_allclose(
            out.numpy(), np.cumsum(values, axis=1), rtol=1e-5, atol=bound, err_msg=f"{f32_w13.name} on {device}"
        )


def test_other_ranks_and_axes_are_refused_by_name() -> None:
    for device in krn.devices():
        with pytest.raises((CaptureError, TargetError), match="rank-2"):
            f32_rank_three[device](
                krn.tensor(np.zeros((8, 8, 2), np.float32), device=device),
                krn.empty((8, 8, 2), dtype=T.f32, device=device),
                launch=krn.Blocks(2, 2),
            )
        with pytest.raises((CaptureError, TargetError), match="out of range"):
            f32_axis_two[device](
                krn.tensor(np.zeros((8, 8), np.float32), device=device),
                krn.empty((8, 8), dtype=T.f32, device=device),
                launch=krn.Blocks(2, 2),
            )
