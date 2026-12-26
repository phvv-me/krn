import numpy as np

from krn import Items, Vector, items, kernel
from krn import types as T
from krn.lang.nv import half2

from ..helpers.named_refusals import admitting

N = 64


@kernel
def half2_add(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.add(a[i], b[i])


@kernel
def half2_sub(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.sub(a[i], b[i])


@kernel
def half2_mul(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.mul(a[i], b[i])


@kernel
def half2_min(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.min(a[i], b[i])


@kernel
def half2_max(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.max(a[i], b[i])


@kernel
def half2_fma(a: Vector[T.u32], b: Vector[T.u32], c: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.fma(a[i], b[i], c[i])


@kernel
def half2_neg(a: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.neg(a[i])


@kernel
def half2_abs(a: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.abs(a[i])


@kernel
def half2_pack(lo: Vector[T.f32], hi: Vector[T.f32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = half2.pack(lo[i], hi[i])


@kernel
def half2_low(x: Vector[T.u32], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = half2.low(x[i])


@kernel
def half2_high(x: Vector[T.u32], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = half2.high(x[i])


def _half_lanes(words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = (words & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = (words >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float64)
    return lo, hi


def _half_words(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    low = lo.astype(np.float16).view(np.uint16).astype(np.uint32)
    high = hi.astype(np.float16).view(np.uint16).astype(np.uint32)
    return low | (high << np.uint32(16))


def _random_half_words(rng: np.random.Generator, n: int) -> np.ndarray:
    return _half_words(rng.uniform(-4, 4, n), rng.uniform(-4, 4, n))


def _check_half(out: np.ndarray, lo: np.ndarray, hi: np.ndarray, label: str) -> None:
    got_lo, got_hi = _half_lanes(out)
    np.testing.assert_allclose(got_lo, lo, rtol=1e-3, atol=1e-3, err_msg=f"{label} low lane")
    np.testing.assert_allclose(got_hi, hi, rtol=1e-3, atol=1e-3, err_msg=f"{label} high lane")


def test_half2_lanes_match_float32_arithmetic_on_every_device() -> None:
    rng = np.random.default_rng(41)
    a, b, c = (_random_half_words(rng, N) for _ in range(3))
    (alo, ahi), (blo, bhi), (clo, chi) = _half_lanes(a), _half_lanes(b), _half_lanes(c)
    cases = (
        (half2_add, (a, b), (alo + blo, ahi + bhi), "half2.add"),
        (half2_sub, (a, b), (alo - blo, ahi - bhi), "half2.sub"),
        (half2_mul, (a, b), (alo * blo, ahi * bhi), "half2.mul"),
        (half2_min, (a, b), (np.minimum(alo, blo), np.minimum(ahi, bhi)), "half2.min"),
        (half2_max, (a, b), (np.maximum(alo, blo), np.maximum(ahi, bhi)), "half2.max"),
        (half2_fma, (a, b, c), (alo * blo + clo, ahi * bhi + chi), "half2.fma"),
    )
    for device in admitting(lambda: half2_add(a, b, np.zeros(N, np.uint32), launch=Items(N))):
        with device:
            for kernel_fn, operands, (lo, hi), label in cases:
                out = np.zeros(N, np.uint32)
                kernel_fn(*operands, out, launch=Items(N))
                _check_half(out, lo, hi, f"{label} on {device.target.arch}")
            out = np.zeros(N, np.uint32)
            half2_neg(a, out, launch=Items(N))
            _check_half(out, -alo, -ahi, f"half2.neg on {device.target.arch}")
            out = np.zeros(N, np.uint32)
            half2_abs(a, out, launch=Items(N))
            _check_half(out, np.abs(alo), np.abs(ahi), f"half2.abs on {device.target.arch}")
            lo_in, hi_in = rng.uniform(-4, 4, N).astype(np.float32), rng.uniform(-4, 4, N).astype(np.float32)
            out = np.zeros(N, np.uint32)
            half2_pack(lo_in, hi_in, out, launch=Items(N))
            _check_half(out, lo_in.astype(np.float64), hi_in.astype(np.float64), f"half2.pack on {device.target.arch}")
            for kernel_fn, lane, label in ((half2_low, 0, "half2.low"), (half2_high, 1, "half2.high")):
                out = np.zeros(N, np.float32)
                kernel_fn(a, out, launch=Items(N))
                np.testing.assert_array_equal(
                    out.astype(np.float64), (alo, ahi)[lane], err_msg=f"{label} on {device.target.arch}"
                )
