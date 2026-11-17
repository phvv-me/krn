"""`Tile.ein` in a kernel on every device `krn.devices()` lists: the canonical matrix product `m k, k n -> m n` of two
tiles equals NumPy einsum, a GEMM K loop over tiles accumulates it, and the orientations that need Tile.transpose are
refused by name at capture."""

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, kernel, pipelined, zeros
from krn import types as T
from krn.errors import CaptureError


@kernel
def gemm(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks].ein("m k, k n -> m n", b[ks, cols])
    out[rows, cols] = acc


@kernel
def transposed_left(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 16)
    out[rows, cols] = a[rows, cols].ein("k m, k n -> m n", b[rows, cols])


@kernel
def swapped_output(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 16)
    out[rows, cols] = a[rows, cols].ein("m k, k n -> n m", b[rows, cols])


def test_a_gemm_k_loop_of_tile_ein_matches_numpy_einsum_on_every_device() -> None:
    rng = np.random.default_rng(16)
    a = rng.standard_normal((32, 48)).astype(np.float32)
    b = rng.standard_normal((48, 32)).astype(np.float32)
    want = np.einsum("mk,kn->mn", a.astype(np.float64), b.astype(np.float64))
    for device in krn.devices():
        out = krn.empty((32, 32), dtype=T.f32, device=device)
        gemm[device](krn.tensor(a, device=device), krn.tensor(b, device=device), out)
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-4, atol=1e-4, err_msg=str(device))


def test_an_operand_or_an_output_in_the_other_order_transposes_its_tile_on_every_device() -> None:
    rng = np.random.default_rng(18)
    a = rng.standard_normal((16, 16)).astype(np.float32)
    b = rng.standard_normal((16, 16)).astype(np.float32)
    wide_a, wide_b = a.astype(np.float64), b.astype(np.float64)
    for device in krn.devices():
        out = krn.empty((16, 16), dtype=T.f32, device=device)
        transposed_left[device](krn.tensor(a, device=device), krn.tensor(b, device=device), out)
        np.testing.assert_allclose(
            out.numpy(), np.einsum("km,kn->mn", wide_a, wide_b), rtol=1e-4, atol=1e-4, err_msg=f"k m on {device}"
        )
        swapped = krn.empty((16, 16), dtype=T.f32, device=device)
        swapped_output[device](krn.tensor(a, device=device), krn.tensor(b, device=device), swapped)
        np.testing.assert_allclose(
            swapped.numpy(), np.einsum("mk,kn->nm", wide_a, wide_b), rtol=1e-4, atol=1e-4, err_msg=f"n m on {device}"
        )


@kernel
def row_sum(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="sum")


@kernel
def row_mean(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="mean")


@kernel
def row_max(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="max")


@kernel
def row_min(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="min")


@kernel
def row_prod(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="prod")


def test_in_kernel_tile_reductions_through_ein_match_numpy_on_every_device() -> None:
    rng = np.random.default_rng(17)
    x = rng.standard_normal((8, 250)).astype(np.float32)
    wide = x.astype(np.float64)
    cases = [
        ("sum", row_sum, wide.sum(axis=1)),
        ("mean", row_mean, wide.mean(axis=1)),
        ("max", row_max, wide.max(axis=1)),
        ("min", row_min, wide.min(axis=1)),
    ]
    for device in krn.devices():
        for label, fn, want in cases:
            out = krn.empty(8, dtype=T.f32, device=device)
            fn[device](krn.tensor(x, device=device), out)
            np.testing.assert_allclose(out.numpy(), want, rtol=1e-5, atol=1e-5, err_msg=f"{label} on {device}")


def test_an_op_outside_the_tile_reductions_is_refused_by_name_on_every_device() -> None:
    x = np.zeros((8, 250), np.float32)
    for device in krn.devices():
        out = krn.empty(8, dtype=T.f32, device=device)
        with pytest.raises(CaptureError, match=r"op='prod' is not in slice 1"):
            row_prod[device](krn.tensor(x, device=device), out)
