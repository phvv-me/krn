"""The NumPy linear-algebra names matmul, matvec, vecmat and vecdot on tiles, on every device `krn.devices()` lists,
each against NumPy in float64 over seeded operands. The bound is Higham's dot-product bound: each entry may differ from
the exact product by (inner + 2) times the unit roundoff of the dtype, times the sum of the absolute products of its
terms, which covers the accumulation in the operand type and the final rounding. matmul takes float32 operands only,
since the tile `@` refuses float64 until its accumulator admits it. matvec, vecmat and vecdot run in float32 everywhere
and in float64 where the target has FLOAT64; a target without it refuses the name by name, which the test asserts."""

import numpy as np
import pytest

import krn
from krn import Const, Matrix, Vector, block, empty, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.linalg import matmul, matvec, vecdot, vecmat
from krn.types.numbers.floating import fp

SHAPES = ((5, 7, 6), (16, 9, 24))


@kernel
def matmul_each(a: Matrix[T.f32], b: Matrix[T.f32], m: Const[int], n: Const[int], k: Const[int]) -> Matrix[T.f32]:
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(m, n)
    c[rows, cols] = matmul(a[rows, slice(0, k)], b[slice(0, k), cols])
    return c


@kernel
def matvec_each[F: fp](a: Matrix[F], x: Vector[F], m: Const[int], n: Const[int]) -> Vector[F]:
    y = empty((a.shape[0],), dtype=a.dtype)
    rows, cols = block.tile(m, n)
    y[rows] = matvec(a[rows, cols], x[cols])
    return y


@kernel
def vecmat_each[F: fp](x: Vector[F], a: Matrix[F], m: Const[int], n: Const[int]) -> Vector[F]:
    y = empty((a.shape[1],), dtype=a.dtype)
    cols = block.tile(n)
    y[cols] = vecmat(x[slice(0, m)], a[slice(0, m), cols])
    return y


@kernel
def vecdot_each[F: fp](a: Matrix[F], b: Matrix[F], m: Const[int], n: Const[int]) -> Vector[F]:
    y = empty((a.shape[0],), dtype=a.dtype)
    rows, cols = block.tile(m, n)
    y[rows] = vecdot(a[rows, cols], b[rows, cols])
    return y


def run(device, kernel_fn, name: str, *args) -> np.ndarray | None:
    """The kernel's result on the device, or None when the target refuses `name` by name, which is checked to name the
    feature and its way out. No numeric result is claimed for a refused name."""
    try:
        return kernel_fn[device](*args).numpy()
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return None


def within_dot(actual: np.ndarray, reference: np.ndarray, absolute: np.ndarray, inner: int, dtype, label: str) -> None:
    """Each entry within Higham's bound for a dot product of `inner` terms: (inner + 2) times the unit roundoff of
    dtype, times the sum of the absolute products, which is `absolute`."""
    bound = (inner + 2) * (np.finfo(dtype).eps / 2) * absolute
    error = np.abs(actual.astype(np.float64) - reference)
    assert np.all(error <= bound), (label, float(np.max(error - bound)))


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def test_matmul_matches_numpy_on_every_device() -> None:
    for m, n, k in SHAPES:
        rng = np.random.default_rng(300 + m)
        a64, b64 = rng.standard_normal((m, k)), rng.standard_normal((k, n))
        a, b = a64.astype(np.float32), b64.astype(np.float32)
        ra, rb = a.astype(np.float64), b.astype(np.float64)
        for device in krn.devices():
            got = run(device, matmul_each, "matmul", a, b, m, n, k)
            if got is not None:
                within_dot(got, ra @ rb, np.abs(ra) @ np.abs(rb), k, np.float32, f"matmul m{m} n{n} k{k}")


def test_matvec_and_vecmat_match_numpy_on_every_device() -> None:
    for m, n, _ in SHAPES:
        rng = np.random.default_rng(310 + m)
        a64, x64, z64 = rng.standard_normal((m, n)), rng.standard_normal(n), rng.standard_normal(m)
        for device in krn.devices():
            for dtype in dtypes(device):
                a, x, z = a64.astype(dtype), x64.astype(dtype), z64.astype(dtype)
                ra, rx, rz = (v.astype(np.float64) for v in (a, x, z))
                got = run(device, matvec_each, "matvec", a, x, m, n)
                if got is not None:
                    within_dot(got, ra @ rx, np.abs(ra) @ np.abs(rx), n, dtype, f"matvec {dtype.__name__}")
                got = run(device, vecmat_each, "vecmat", z, a, m, n)
                if got is not None:
                    within_dot(got, rz @ ra, np.abs(rz) @ np.abs(ra), m, dtype, f"vecmat {dtype.__name__}")


def test_vecdot_matches_numpy_on_every_device() -> None:
    for m, n, _ in SHAPES:
        rng = np.random.default_rng(320 + m)
        a64, b64 = rng.standard_normal((m, n)), rng.standard_normal((m, n))
        for device in krn.devices():
            for dtype in dtypes(device):
                a, b = a64.astype(dtype), b64.astype(dtype)
                got = run(device, vecdot_each, "vecdot", a, b, m, n)
                if got is not None:
                    ra, rb = a.astype(np.float64), b.astype(np.float64)
                    within_dot(
                        got,
                        np.sum(ra * rb, axis=1),
                        np.sum(np.abs(ra) * np.abs(rb), axis=1),
                        n,
                        dtype,
                        f"vecdot {dtype.__name__}",
                    )


def test_float64_is_refused_by_name_where_the_target_lacks_it() -> None:
    square = np.zeros((4, 4), np.float64)
    vector = np.zeros(4, np.float64)
    cases = (
        (matvec_each, (square, vector, 4, 4)),
        (vecmat_each, (vector, square, 4, 4)),
        (vecdot_each, (square, square, 4, 4)),
    )
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        for kernel_fn, args in cases:
            with pytest.raises(TargetError, match=r"is not available on .*: f64 operands") as refused:
                kernel_fn[device](*args)
            assert "Instead:" in str(refused.value), str(refused.value)
