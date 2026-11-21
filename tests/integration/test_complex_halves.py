"""`c32`, the complex value of two `f16` parts, on every device `krn.devices()` lists.

NumPy has no complex type of two float16 parts, so a `c32` array is a record of the two, the real part first, four
bytes an element as the device holds it. The 4 operators are the half precision arithmetic of the parts: a sum, a
difference and a product are checked bit for bit against the same formulas in NumPy's float16, and a quotient, which
is Smith's division, is held to 4 units of the last place. A function of `krn.math` with a `c64` form and no
`c32` one computes in `c64` and rounds each part once, as the same conversions written in the kernel do, so it
is held to half a unit of the last place of the larger part against NumPy's complex128 value. A conversion to a
wider complex type is exact and one to `c32` rounds each part once."""

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, items, kernel, math
from krn import types as T
from krn.errors import ConstantOverflowError

HALF_COMPLEX = np.dtype([("real", np.float16), ("imag", np.float16)])
ROUNDED_ONCE = 0.51  # units of the last place of the larger part: a half of one, and what the c64 value is off by
QUOTIENT = 4.0  # the same units for Smith's division in half arithmetic: 2 divisions, 3 products and 2 sums
SIDE = 8  # the side of the tile


@kernel
def arithmetic(z: Vector[T.c32], w: Vector[T.c32], out: Matrix[T.c32]) -> None:
    for i in items(z.shape[0]):
        out[0, i] = z[i] + w[i]
        out[1, i] = z[i] - w[i]
        out[2, i] = z[i] * w[i]
        out[3, i] = -z[i].conj() + T.c32(0.5, -2.0)


@kernel
def functions(z: Vector[T.c32], w: Vector[T.c32], out: Matrix[T.c32], size: Vector[T.f16]) -> None:
    for i in items(z.shape[0]):
        out[0, i] = z[i] / w[i]
        wide = z[i].to(T.c64)
        out[1, i] = math.exp(wide).to(T.c32)
        out[2, i] = math.sqrt(wide).to(T.c32)
        out[3, i] = math.log(wide).to(T.c32)
        out[4, i] = math.pow(wide, w[i].to(T.c64)).to(T.c32)
        size[i] = abs(wide).to(T.f16)


@kernel
def converted(z: Vector[T.c32], x: Vector[T.f16], v: Vector[T.c64], wide: Vector[T.c64], back: Matrix[T.c32]) -> None:
    for i in items(z.shape[0]):
        wide[i] = z[i].to(T.c64)
        back[0, i] = v[i].to(T.c32)
        back[1, i] = x[i].to(T.c32)


@kernel
def tiles(a: Matrix[T.c32], b: Matrix[T.c32], out: Matrix[T.c32], size: Matrix[T.f16]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = math.exp(a[rows, cols]) * b[rows, cols] + math.sqrt(a[rows, cols])
    size[rows, cols] = math.abs(a[rows, cols].to(T.c64)).to(T.f16)


@kernel
def cosines(z: Vector[T.c32], out: Vector[T.c32]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.cos(z[i])


@kernel
def past_the_type(out: Vector[T.c32]) -> None:
    for i in items(out.shape[0]):
        out[i] = T.c32(1.0e6, 0.0)


def halves(values: np.ndarray) -> np.ndarray:
    """Complex `values` of any shape as a `c32` array of that shape, each part rounded to float16."""
    records = np.zeros(values.shape, HALF_COMPLEX)
    records["real"], records["imag"] = values.real, values.imag
    return records


def exact(records: np.ndarray) -> np.ndarray:
    """A `c32` array as the complex128 array of the same values."""
    wide = np.zeros(records.shape, np.complex128)
    wide.real, wide.imag = records["real"], records["imag"]
    return wide


def sample(count: int, seed: int) -> np.ndarray:
    """A seeded `c32` array of shape (count,), its parts normal values times a power of ten from 1e-2 to 10."""
    rng = np.random.default_rng(seed)
    parts = rng.standard_normal((2, count)) * 10.0 ** rng.uniform(-2, 1, count)
    return halves(parts[0] + 1j * parts[1])


def units(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """The error of each `c32` value of `got` against the complex128 `want`, in units of the last place a half holds
    of the larger part of `want`. Both have shape (n,)."""
    larger = np.maximum(np.abs(want.real), np.abs(want.imag))
    spacing = 2.0 ** (np.floor(np.log2(larger)) - 10)
    difference = exact(got) - want
    return np.maximum(np.abs(difference.real), np.abs(difference.imag)) / spacing


def test_a_sum_a_difference_and_a_product_of_c32_values_are_half_arithmetic_of_the_parts_on_every_device() -> None:
    z, w = sample(256, 5), sample(256, 6)
    a, b, c, d = z["real"], z["imag"], w["real"], w["imag"]
    half = np.float16
    want = np.zeros((4, 256), HALF_COMPLEX)
    want["real"][:3], want["imag"][:3] = (a + c, a - c, a * c - b * d), (b + d, b - d, a * d + b * c)
    want["real"][3], want["imag"][3] = -a + half(0.5), b + half(-2.0)
    for device in krn.devices():
        out = np.zeros((4, 256), HALF_COMPLEX)
        arithmetic[device](z, w, out)
        assert np.array_equal(out, want), (device.target.arch, np.flatnonzero(out != want)[:4])


def test_a_function_with_no_c32_form_computes_in_c64_and_rounds_each_part_once_on_every_device() -> None:
    z = sample(256, 3)
    want = np.cos(exact(z))
    larger = np.maximum(np.abs(want.real), np.abs(want.imag))
    kept = (larger > 0.5) & (larger < 8000.0)  # where a half holds both parts as normal values
    for device in krn.devices():
        out = np.zeros(256, HALF_COMPLEX)
        cosines[device](z, out)
        assert units(out[kept], want[kept]).max() <= ROUNDED_ONCE, device.target.arch


def test_a_function_of_a_c32_value_converted_to_c64_is_rounded_once_on_every_device() -> None:
    z, w = sample(256, 7), sample(256, 8)
    z[:4] = halves(np.array([-4 + 0.0j, complex(-4, -0.0), 1 + 0j, 0.5 - 2j]))
    wide, other = exact(z), exact(w)
    with np.errstate(all="ignore"):
        wants = (wide / other, np.exp(wide), np.sqrt(wide), np.log(wide), wide**other)
    for device in krn.devices():
        out, size = np.zeros((5, 256), HALF_COMPLEX), np.zeros(256, np.float16)
        functions[device](z, w, out, size)
        for row, want, bound in zip(out, wants, (QUOTIENT, *[ROUNDED_ONCE] * 4), strict=True):
            larger = np.maximum(np.abs(want.real), np.abs(want.imag))
            kept = (larger > 0.5) & (larger < 8000.0)  # where a half holds both parts as normal values
            assert units(row[kept], want[kept]).max() <= bound, device.target.arch
        assert np.array_equal(size, np.abs(wide).astype(np.float16)), device.target.arch
        # the branch cut of the square root is chosen by the sign of a zero imaginary part
        assert out[2][:2].tolist() == [(0.0, 2.0), (0.0, -2.0)], (device.target.arch, out[2][:2])


def test_a_c32_value_widens_exactly_and_a_wider_value_rounds_each_part_once_on_every_device() -> None:
    z = sample(64, 9)
    x = np.linspace(-3.0, 3.0, 64).astype(np.float16)
    v = (exact(sample(64, 10)) * (1.0 + 2.0**-13)).astype(np.complex64)
    v[:3] = [complex(1.0e6, -1.0e6), complex(np.inf, 1.0e-9), complex(np.nan, -0.0)]
    with np.errstate(over="ignore"):
        narrowed = halves(v)
    for device in krn.devices():
        wide, back = np.zeros(64, np.complex64), np.zeros((2, 64), HALF_COMPLEX)
        converted[device](z, x, v, wide, back)
        assert np.array_equal(wide, exact(z).astype(np.complex64)), device.target.arch
        assert np.array_equal(back[0]["real"], narrowed["real"], equal_nan=True), device.target.arch
        assert np.array_equal(back[0]["imag"], narrowed["imag"], equal_nan=True), device.target.arch
        assert np.array_equal(back[1]["real"], x) and not back[1]["imag"].any(), device.target.arch


def test_a_function_of_a_c32_tile_is_the_function_of_each_element_on_every_device() -> None:
    a, b = sample(SIDE * SIDE, 11).reshape(SIDE, SIDE), sample(SIDE * SIDE, 12).reshape(SIDE, SIDE)
    a["real"], a["imag"] = np.clip(a["real"], -4, 4), np.clip(a["imag"], -4, 4)
    wide = exact(a)
    want = np.exp(wide) * exact(b) + np.sqrt(wide)
    for device in krn.devices():
        out, size = np.zeros((SIDE, SIDE), HALF_COMPLEX), np.zeros((SIDE, SIDE), np.float16)
        tiles[device](a, b, out, size)
        # a product and a sum of rounded halves: 3 units of the last place of the larger of the two terms
        bound = 3e-3 * (np.abs(np.exp(wide) * exact(b)) + 2)
        assert np.allclose(exact(out), want, rtol=0, atol=bound), device.target.arch
        assert np.array_equal(size, np.abs(wide).astype(np.float16)), device.target.arch


def test_a_literal_that_a_half_does_not_hold_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(ConstantOverflowError, match="f16"):
            past_the_type[device](np.zeros(4, HALF_COMPLEX))
