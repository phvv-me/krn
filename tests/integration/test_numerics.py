"""Integer bit functions, float math, fused multiply-add, extrema, clip and wrapping arithmetic on every device
`krn.devices()` lists. Each result is checked against Python integers or float64 NumPy, which share no code with
the kernels."""

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T


@kernel
def bit_functions(
    x: Vector[T.u32], ones: Vector[T.u32], flipped: Vector[T.u32], zeros: Vector[T.u32], low: Vector[T.u32]
) -> None:
    for i in items(x.shape[0]):
        ones[i] = math.popc(x[i])
        flipped[i] = math.brev(x[i])
        zeros[i] = math.clz(x[i])
        low[i] = math.ffs(x[i])


@kernel
def popcount64(x: Vector[T.u64], ones: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        ones[i] = math.popc(x[i])


@kernel
def float_math(x: Vector[T.f32], roots: Vector[T.f32], exps: Vector[T.f32], whole: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        roots[i] = math.sqrt(x[i])
        exps[i] = math.exp(x[i])
        whole[i] = math.trunc(x[i])


@kernel
def fused(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i])


@kernel
def extrema(x: Vector[T.f32], y: Vector[T.f32], hi: Vector[T.f32], lo: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        hi[i] = math.max(x[i], y[i], T.f32(0.5))
        lo[i] = math.min(x[i], y[i])


@kernel
def clipped(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.clip(x[i], T.f32(0.0), T.f32(1.0))


@kernel
def wrapped(x: Vector[T.i32], y: Vector[T.i32], product: Vector[T.i32], total: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        product[i] = x[i] * y[i]
        total[i] = x[i] + y[i]


@kernel
def scaled_by_literals(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * 1e30 * 1e-30


def test_bit_functions_match_python_integers_on_every_device() -> None:
    rng = np.random.default_rng(1)
    x = np.concatenate([np.array([0, 1, 2**31, 2**32 - 1], np.uint32), rng.integers(0, 2**32, 600, dtype=np.uint32)])
    values = [int(v) for v in x]
    want = (
        [v.bit_count() for v in values],
        [int(format(v, "032b")[::-1], 2) for v in values],
        [32 - v.bit_length() for v in values],
        [(v & -v).bit_length() for v in values],
    )
    for device in krn.devices():
        outs = [np.zeros_like(x) for _ in want]
        bit_functions[device](x, *outs, launch=Items(x.size))
        for got, expect in zip(outs, want, strict=True):
            np.testing.assert_array_equal(got, expect)


def test_popcount_of_a_64_bit_integer_matches_python_on_every_device() -> None:
    rng = np.random.default_rng(2)
    x = np.concatenate([np.array([0, 1, 2**63, 2**64 - 1], np.uint64), rng.integers(0, 2**63, 300, dtype=np.uint64)])
    for device in krn.devices():
        ones = np.zeros(x.size, np.uint32)
        popcount64[device](x, ones, launch=Items(x.size))
        np.testing.assert_array_equal(ones, [int(v).bit_count() for v in x])


def test_float_functions_agree_with_float64_within_float32_rounding() -> None:
    x = np.abs(np.concatenate([np.linspace(0.0, 9.0, 500), np.linspace(-5.0, 5.0, 500)])).astype(np.float32)
    reference = x.astype(np.float64)
    for device in krn.devices():
        roots, exps, whole = (np.zeros_like(x) for _ in range(3))
        float_math[device](x, roots, exps, whole, launch=Items(x.size))
        np.testing.assert_allclose(roots, np.sqrt(reference), rtol=2**-22)
        np.testing.assert_allclose(exps, np.exp(reference), rtol=2**-20)
        np.testing.assert_array_equal(whole, np.trunc(reference).astype(np.float32))


def test_fma_rounds_once_so_a_cancelled_product_keeps_its_low_bits_on_every_device() -> None:
    a = np.full(1, 1 + 2**-12, np.float32)
    c = np.full(1, -(1 + 2**-11), np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        fused[device](a, a, c, out, launch=Items(1))
        assert out[0] == np.float32(2**-24), out[0]


def test_max_and_min_propagate_nan_and_take_any_number_of_operands_on_every_device() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal(400).astype(np.float32)
    y = rng.standard_normal(400).astype(np.float32)
    x[::37] = np.float32(np.nan)
    for device in krn.devices():
        hi, lo = np.zeros_like(x), np.zeros_like(x)
        extrema[device](x, y, hi, lo, launch=Items(x.size))
        np.testing.assert_array_equal(hi, np.maximum(np.maximum(x, y), np.float32(0.5)))
        np.testing.assert_array_equal(lo, np.minimum(x, y))


def test_clip_to_ordered_bounds_propagates_nan_on_every_device() -> None:
    x = np.linspace(-2.0, 3.0, 501).astype(np.float32)
    x[::50] = np.float32(np.nan)
    want = np.minimum(np.maximum(x, np.float32(0.0)), np.float32(1.0))
    for device in krn.devices():
        out = np.zeros_like(x)
        clipped[device](x, out, launch=Items(x.size))
        np.testing.assert_array_equal(out, want)


def test_a_float32_literal_is_float32_so_its_arithmetic_matches_numpy_on_every_device() -> None:
    x = np.random.default_rng(5).standard_normal(4096).astype(np.float32)
    want = x * np.float32(1e30) * np.float32(1e-30)
    for device in krn.devices():
        out = np.zeros_like(x)
        scaled_by_literals[device](x, out, launch=Items(x.size))
        np.testing.assert_array_equal(out, want)


def test_integer_arithmetic_matches_numpy_modular_arithmetic_on_every_device() -> None:
    rng = np.random.default_rng(4)
    x = rng.integers(-(2**31), 2**31, 500, dtype=np.int32)
    y = rng.integers(-(2**31), 2**31, 500, dtype=np.int32)
    with np.errstate(over="ignore"):
        want_product, want_total = x * y, x + y
    for device in krn.devices():
        product, total = np.zeros_like(x), np.zeros_like(x)
        wrapped[device](x, y, product, total, launch=Items(x.size))
        np.testing.assert_array_equal(product, want_product)
        np.testing.assert_array_equal(total, want_total)
