"""`c16` and `c8`, the complex values of two `f8e4m3fn` parts and of two `f4e2m1` parts, on every device
`krn.devices()` lists. A `c8` value is one byte, the code of its real part in the low 4 bits, so its host array is a
record of that byte; it is checked over all 256 values.

Its parts are stored and converted, never computed on, so a `c16` value is read, converted to `c64`, computed there and
converted back, each part rounded once to the nearest code, as a real `f8e4m3fn` value is. Its host array is a record of
two ml_dtypes float8_e4m3fn codes, the real part first, two bytes an element as the device holds it. The references
are the same conversions in ml_dtypes and NumPy's complex64 arithmetic. Arithmetic on a `c16` value and a function of
it are refused by name."""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, math
from krn import types as T
from krn.errors import CaptureError

E4M3 = ml_dtypes.float8_e4m3fn
STORED_COMPLEX = np.dtype([("real", E4M3), ("imag", E4M3)])


@kernel
def turned(z: Vector[T.c16], wide: Vector[T.c64], out: Vector[T.c16]) -> None:
    for i in items(z.shape[0]):
        value = z[i].to(T.c64)
        wide[i] = value
        out[i] = (value * T.c64(0.0, 1.0) + 0.5).to(T.c16)


@kernel
def parts(z: Vector[T.c16], real: Vector[T.f8e4m3fn], imag: Vector[T.f32], swapped: Vector[T.c16]) -> None:
    for i in items(z.shape[0]):
        real[i] = z[i].real
        imag[i] = z[i].imag.to(T.f32)
        swapped[i] = T.c16(z[i].imag, z[i].real)


@kernel
def multiplied(z: Vector[T.c16], out: Vector[T.c16]) -> None:
    for i in items(z.shape[0]):
        out[i] = z[i] * z[i]


@kernel
def negated(z: Vector[T.c16], out: Vector[T.c16]) -> None:
    for i in items(z.shape[0]):
        out[i] = -z[i]


@kernel
def exponential(z: Vector[T.c16], out: Vector[T.c16]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.exp(z[i])


def stored(count: int, seed: int) -> np.ndarray:
    """A seeded `c16` array of shape (count,): parts within 100, each rounded to its nearest code."""
    rng = np.random.default_rng(seed)
    records = np.zeros(count, STORED_COMPLEX)
    scale = 10.0 ** rng.uniform(-1, 2, (2, count))
    records["real"], records["imag"] = (rng.uniform(-1, 1, (2, count)) * scale).astype(np.float32)
    return records


def test_a_c16_value_is_read_converted_and_stored_with_each_part_rounded_once_on_every_device() -> None:
    z = stored(256, 3)
    exact = z["real"].astype(np.float32) + 1j * z["imag"].astype(np.float32)
    result = exact.astype(np.complex64) * np.complex64(1j) + np.float32(0.5)
    for device in krn.devices():
        wide, out = np.zeros(256, np.complex64), np.zeros(256, STORED_COMPLEX)
        turned[device](z, wide, out)
        assert np.array_equal(wide, exact.astype(np.complex64)), device.target.arch
        for name, part in (("real", result.real), ("imag", result.imag)):
            codes = part.astype(E4M3).view(np.uint8)
            assert np.array_equal(out[name].view(np.uint8), codes), (device.target.arch, name)


def test_the_parts_of_a_c16_value_are_its_codes_and_two_codes_build_one_on_every_device() -> None:
    z = stored(64, 4)
    for device in krn.devices():
        real, imag, swapped = np.zeros(64, E4M3), np.zeros(64, np.float32), np.zeros(64, STORED_COMPLEX)
        parts[device](z, real, imag, swapped)
        assert np.array_equal(real.view(np.uint8), z["real"].view(np.uint8)), device.target.arch
        assert np.array_equal(imag, z["imag"].astype(np.float32)), device.target.arch
        assert np.array_equal(swapped["real"].view(np.uint8), z["imag"].view(np.uint8)), device.target.arch
        assert np.array_equal(swapped["imag"].view(np.uint8), z["real"].view(np.uint8)), device.target.arch


@pytest.mark.parametrize(
    ("computed", "reason"),
    [
        (multiplied, r"`\*` on c16: c16 values are stored and converted, not computed; convert with \.to\(T\.c64\)"),
        (negated, r"`-` on c16: c16 values are stored and converted, not computed; convert with \.to\(T\.c64\)"),
        (exponential, r"the argument is c16\. Instead: convert it with \.to\(T\.c64\)"),
    ],
    ids=["product", "negation", "function"],
)
def test_arithmetic_and_a_function_of_a_c16_value_are_refused_by_name_on_every_device(
    computed: krn.Kernel, reason: str
) -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=reason):
            computed[device](stored(4, 5), np.zeros(4, STORED_COMPLEX))


E2M1 = ml_dtypes.float4_e2m1fn
NIBBLES = np.dtype([("nibbles", np.uint8)])  # the host array of a `T.c8` tensor: both codes of a value in one byte


@kernel
def turned_in_a_byte(
    z: Vector[T.c8], wide: Vector[T.c64], out: Vector[T.c8], real: Vector[T.f4e2m1], imag: Vector[T.f32]
) -> None:
    for i in items(z.shape[0]):
        value = z[i].to(T.c64)
        wide[i] = value
        out[i] = (value * T.c64(0.0, 1.0)).to(T.c8)
        real[i] = z[i].real
        imag[i] = z[i].imag.to(T.f32)


@kernel
def multiplied_in_a_byte(z: Vector[T.c8], out: Vector[T.c8]) -> None:
    for i in items(z.shape[0]):
        out[i] = z[i] * z[i]


def in_a_byte(real: np.ndarray, imag: np.ndarray) -> np.ndarray:
    """2 float arrays of shape (n,) as a `c8` array: the code of the real part in the low 4 bits of each byte."""
    held = np.zeros(real.shape, NIBBLES)
    held["nibbles"] = (real.astype(E2M1).view(np.uint8) & 15) | (imag.astype(E2M1).view(np.uint8) << 4)
    return held


def test_a_c8_value_is_two_codes_in_one_byte_read_converted_and_stored_on_every_device() -> None:
    codes = np.arange(16, dtype=np.uint8).view(E2M1).astype(np.float32)  # every f4e2m1 value, -0 among them
    real, imag = np.repeat(codes, 16), np.tile(codes, 16)
    z = in_a_byte(real, imag)
    turned = (real + 1j * imag).astype(np.complex64) * np.complex64(1j)
    for device in krn.devices():
        wide, out = np.zeros(256, np.complex64), np.zeros(256, NIBBLES)
        low, high = np.zeros(256, E2M1), np.zeros(256, np.float32)
        turned_in_a_byte[device](z, wide, out, low, high)
        assert np.array_equal(wide.real, real) and np.array_equal(wide.imag, imag), device.target.arch
        assert np.array_equal(low.view(np.uint8) & 15, z["nibbles"] & 15), device.target.arch
        assert np.array_equal(high, imag), device.target.arch
        # a quarter turn moves each code to the other half of the byte, with the sign of the new real part flipped
        stored = np.zeros(256, np.complex64)
        stored.real = (out["nibbles"] & 15).view(E2M1).astype(np.float32)
        stored.imag = (out["nibbles"] >> 4).view(E2M1).astype(np.float32)
        assert np.array_equal(stored, turned), device.target.arch


def test_arithmetic_on_a_c8_value_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"`\*` on c8: c8 values are stored and converted, not computed"):
            multiplied_in_a_byte[device](np.zeros(4, NIBBLES), np.zeros(4, NIBBLES))
