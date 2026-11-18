"""`krn.math` on every device `krn.devices()` lists: the package attribute and the from-import compute `exp` alike, and
a function Apple lacks is refused by name with its way out."""

import warnings
from collections.abc import Callable

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError, PrecisionWarning, TargetError
from krn.facts.targets import NV, Apple, Flush
from krn.frontend.kernel import Kernel
from krn.runtime.api import Device
from tests.kernels import math_callers as callers


def test_the_package_attribute_and_the_from_import_compute_exp_on_every_device() -> None:
    x = np.array([1.5], np.float32)
    for device in krn.devices():
        if not isinstance(device.target, Apple | NV):
            continue
        for entry in (callers.entry_attribute, callers.entry_import):
            out = np.zeros(1, np.float32)
            entry[device](x, out, launch=Items(1))
            assert np.isclose(out[0], np.exp(x[0]), rtol=1e-6), (device, out)


def test_a_float_literal_is_refused_by_name_in_an_integer_position_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"literal 2\.5 is a float, and i32 takes an integer") as refused:
            capture(callers.entry_ldexp_float_exponent, target=device)
        assert "write an int literal" in str(refused.value), str(refused.value)


def test_a_half_precision_exp_takes_the_device_form_or_is_refused_by_name_on_every_device() -> None:
    """Apple prints the half-precision exp of Metal; a target with no half form refuses the call and names the
    conversion to write, since krn computes no function in a wider type for its caller."""
    x = np.array([1.5], np.float16)
    want = np.exp(x.astype(np.float64)).astype(np.float16)
    for device in krn.devices():
        out = np.zeros(1, np.float16)
        if not isinstance(device.target, Apple):
            with pytest.raises(TargetError, match=r"exp has no f16 form.*convert the operand with \.to\(T\.f32\)"):
                callers.entry_exp_half[device](x, out, launch=Items(1))
            continue
        routes = capture(callers.entry_exp_half, target=device).routes
        native = [route.text for route in routes if route.kind == "native" and route.name == "exp"]
        assert len(native) == 1 and "air.exp.f16" in native[0], (device, native)
        callers.entry_exp_half[device](x, out, launch=Items(1))
        assert abs(int(out.view(np.int16)[0]) - int(want.view(np.int16)[0])) <= 1, (device, out, want)


def test_a_half_precision_copysign_takes_the_sign_bit_of_a_nan_operand_on_every_device() -> None:
    x = np.array([0x03FE], np.uint16).view(np.float16)
    y = np.array([0xFE00], np.uint16).view(np.float16)
    for device in krn.devices():
        out = np.zeros(1, np.float16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            callers.entry_copysign_half[device](x, y, out, launch=Items(1))
        assert out.view(np.uint16)[0] == 0x83FE, (device, out)


def test_a_half_precision_zero_keeps_its_sign_through_the_device_sin_tan_and_asin_on_every_device() -> None:
    x = np.array([-0.0], np.float16)
    for device in krn.devices():
        out = np.zeros(3, np.float16)
        if not isinstance(device.target, Apple):  # no half form of these on the target: refused by name
            with pytest.raises(TargetError, match="has no f16 form"):
                callers.entry_signed_zero_half[device](x, out, launch=Items(1))
            continue
        callers.entry_signed_zero_half[device](x, out, launch=Items(1))
        assert np.signbit(out).all(), (device, out)


def test_a_float_literal_takes_the_float_of_an_integer_base_on_every_device() -> None:
    """The i32 base converts to f32, the float of its width, and the literal takes f32, never the integer type."""
    n = np.array([3], np.int32)
    for device in krn.devices():
        widened = [route.text for route in capture(callers.entry_pow_integer_base, target=device).routes]
        assert any("converted i32 to f32" in text for text in widened), (device, widened)
        out = np.zeros(1, np.float32)
        callers.entry_pow_integer_base[device](n, out, launch=Items(1))
        assert out[0] == 9.0, (device, out)


FLT_MIN = float(np.finfo(np.float32).tiny)
EDGES = np.array(
    [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-40, -1e-40, 1e-38, -1e-38, 1.0, -1.0, 0.5, 2.0, -3.25, 100.0, 3.4e38],
    np.float32,
)
BOUNDED = EDGES[:-1]  # without the largest magnitudes, where a trigonometric argument reduction is least accurate


@kernel
def sqrt_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


@kernel
def floor_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.floor(x[i])


@kernel
def ceil_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.ceil(x[i])


@kernel
def trunc_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.trunc(x[i])


@kernel
def recip_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.recip(x[i])


@kernel
def rsqrt_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.rsqrt(x[i])


@kernel
def div_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.div(x[i], y[i])


@kernel
def sub_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] - y[i]


@kernel
def isnan_each(x: Vector[T.f32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.isnan(x[i])


@kernel
def isfinite_each(x: Vector[T.f32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.isfinite(x[i])


@kernel
def copysign_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.copysign(x[i], y[i])


@kernel
def ldexp_each(x: Vector[T.f32], exponent: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.ldexp(x[i], exponent[i])


@kernel
def fma_each(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i])


@kernel
def exp_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


@kernel
def exp2_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp2(x[i])


@kernel
def exp10_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i])


@kernel
def log_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log(x[i])


@kernel
def log2_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log2(x[i])


@kernel
def log10_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log10(x[i])


@kernel
def sin_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sin(x[i])


@kernel
def cos_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cos(x[i])


@kernel
def tan_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tan(x[i])


@kernel
def tanh_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i])


@kernel
def asin_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.asin(x[i])


@kernel
def acos_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.acos(x[i])


@kernel
def atan_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atan(x[i])


@kernel
def atan2_each(y: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.atan2(y[i], x[i])


@kernel
def sinh_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinh(x[i])


@kernel
def cosh_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cosh(x[i])


@kernel
def asinh_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.asinh(x[i])


@kernel
def acosh_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.acosh(x[i])


@kernel
def atanh_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atanh(x[i])


@kernel
def sinpi_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinpi(x[i])


@kernel
def cospi_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cospi(x[i])


@kernel
def tanpi_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanpi(x[i])


@kernel
def fmod_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fmod(x[i], y[i])


@kernel
def nextafter_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.nextafter(x[i], y[i])


@kernel
def pow_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.pow(x[i], y[i])


def _flags(device: Device, name: str) -> Flush:
    """The flush flags a device's table names for an operation: none where the device flushes nothing it measured."""
    return (device.target.denormal_flushes or {}).get(name, Flush(0))


def _flushed(values: np.ndarray, flags: Flush) -> np.ndarray:
    """The values a device with these flags reads or writes: each subnormal becomes a zero of its sign."""
    if not flags:
        return values
    subnormal = (values != 0) & (np.abs(values) < FLT_MIN)
    return np.where(subnormal, np.copysign(values.dtype.type(0), values), values)


def _expected(reference: Callable[..., np.ndarray], inputs: tuple[np.ndarray, ...], flags: Flush) -> np.ndarray:
    """What a device should return for the inputs: the float64 reference of the inputs it reads, rounded to float32,
    with the results it flushes replaced by zero. The reference is independent of the kernels, which run in float32."""
    read = [_flushed(v, flags & Flush.INPUT) if v.dtype == np.float32 else v for v in inputs]
    with np.errstate(all="ignore"):
        result = reference(*[v.astype(np.float64) for v in read]).astype(np.float32)
    return _flushed(result, flags & Flush.OUTPUT)


def _assert_within_ulps(got: np.ndarray, expected: np.ndarray, ulps: int, label: str) -> None:
    """Equal, or both NaN, or within `ulps` units in the last place of the expected value, which is the float32 spacing
    at its magnitude. A zero expected value must also carry the sign of zero the reference gives."""
    spacing = np.spacing(np.abs(expected)).astype(np.float32)
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    with np.errstate(invalid="ignore"):
        near = np.isfinite(expected) & (np.abs(got - expected) <= ulps * spacing)
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | near) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True)))


def _check_float(kernel: Kernel[..., None], name: str, reference: Callable[..., np.ndarray], values, ulps: int) -> None:
    """Run a float kernel on every device over the values, and compare each result with the reference within ulps."""
    arrays = list(values)
    for device in krn.devices():
        out = np.zeros(arrays[0].size, np.float32)
        kernel[device](*arrays, out, launch=Items(out.size))
        expected = _expected(reference, tuple(arrays), _flags(device, name))
        _assert_within_ulps(out, expected, ulps, f"{name} on {device.target.arch}")


def _check_predicate(kernel: Kernel[..., None], reference: Callable[[np.ndarray], np.ndarray]) -> None:
    x = EDGES
    for device in krn.devices():
        out = np.zeros(x.size, np.bool_)
        kernel[device](x, out, launch=Items(x.size))
        np.testing.assert_array_equal(out, reference(x), err_msg=str(device.target.arch))


def _rolled(values: np.ndarray, shift: int) -> np.ndarray:
    return np.roll(values, shift)


def test_sqrt_matches_numpy_on_every_device() -> None:
    _check_float(sqrt_each, "sqrt", np.sqrt, [BOUNDED], ulps=1)


def test_floor_matches_numpy_on_every_device() -> None:
    _check_float(floor_each, "floor", np.floor, [BOUNDED], ulps=0)


def test_ceil_matches_numpy_on_every_device() -> None:
    _check_float(ceil_each, "ceil", np.ceil, [BOUNDED], ulps=0)


def test_trunc_matches_numpy_on_every_device() -> None:
    _check_float(trunc_each, "trunc", np.trunc, [BOUNDED], ulps=0)


def test_recip_matches_numpy_on_every_device() -> None:
    _check_float(recip_each, "recip", lambda v: 1.0 / v, [BOUNDED], ulps=1)


def test_rsqrt_matches_numpy_on_every_device() -> None:
    _check_float(rsqrt_each, "rsqrt", lambda v: 1.0 / np.sqrt(v), [BOUNDED], ulps=2)


def test_div_matches_numpy_on_every_device() -> None:
    _check_float(div_each, "div", np.divide, [BOUNDED, _rolled(BOUNDED, 3)], ulps=1)


def test_isnan_matches_numpy_on_every_device() -> None:
    _check_predicate(isnan_each, np.isnan)


def test_isfinite_matches_numpy_on_every_device() -> None:
    _check_predicate(isfinite_each, np.isfinite)


def test_copysign_matches_numpy_on_every_device() -> None:
    _check_float(copysign_each, "copysign", np.copysign, [EDGES, _rolled(EDGES, 2)], ulps=0)


def test_ldexp_matches_numpy_on_every_device() -> None:
    exponent = np.resize(np.array([0, 1, -1, 3, -130, 130, -149, 127], np.int32), BOUNDED.size)
    _check_float(ldexp_each, "ldexp", lambda v, e: np.ldexp(v, e.astype(np.int32)), [BOUNDED, exponent], ulps=0)


def test_fma_matches_numpy_on_every_device() -> None:
    _check_float(fma_each, "fma", lambda a, b, c: a * b + c, [BOUNDED, _rolled(BOUNDED, 1), _rolled(BOUNDED, 2)], 1)


def test_exp_matches_numpy_on_every_device() -> None:
    _check_float(exp_each, "exp", np.exp, [BOUNDED], ulps=2)


def test_exp2_matches_numpy_on_every_device() -> None:
    _check_float(exp2_each, "exp2", np.exp2, [BOUNDED], ulps=8)


def test_exp10_matches_numpy_on_every_device() -> None:
    _check_float(exp10_each, "exp10", lambda v: np.power(10.0, v), [BOUNDED], ulps=8)


NEAR_ONE = np.array(
    [1.0, np.nextafter(np.float32(1), np.float32(2)), np.nextafter(np.float32(1), np.float32(0)), 0.9999999, 1.0000001],
    np.float32,
)  # the logarithms are least accurate in relative terms where the result is near zero


def test_log_matches_numpy_on_every_device() -> None:
    _check_float(log_each, "log", np.log, [np.concatenate([BOUNDED, NEAR_ONE])], ulps=3)


def test_log2_matches_numpy_on_every_device() -> None:
    _check_float(log2_each, "log2", np.log2, [np.concatenate([BOUNDED, NEAR_ONE])], ulps=3)


def test_log10_matches_numpy_on_every_device() -> None:
    _check_float(log10_each, "log10", np.log10, [np.concatenate([BOUNDED, NEAR_ONE])], ulps=2)


def test_sin_matches_numpy_on_every_device() -> None:
    _check_float(sin_each, "sin", np.sin, [BOUNDED], ulps=6)


def test_cos_matches_numpy_on_every_device() -> None:
    _check_float(cos_each, "cos", np.cos, [BOUNDED], ulps=8)


def test_tan_matches_numpy_on_every_device() -> None:
    _check_float(tan_each, "tan", np.tan, [BOUNDED], ulps=8)


def test_tanh_matches_numpy_on_every_device() -> None:
    _check_float(tanh_each, "tanh", np.tanh, [BOUNDED], ulps=3)


UNIT = np.array([0.0, -0.0, 1e-40, -1e-40, 1e-38, 0.25, -0.25, 0.999, -0.999, 1.0, -1.0], np.float32)
OPEN_UNIT = UNIT[:-2]  # inside (-1, 1), where atanh is finite
ABOVE_ONE = np.array([1.0, 1.0000001, 1.5, 2.0, 3.25, 100.0, 1e6, np.inf], np.float32)
# Not an integer or a half integer: there the float64 sin(pi * x) and cos(pi * x) are rounding residues, not zero
FINITE_ARGUMENTS = np.array(
    [0.0, -0.0, 0.1, -0.3, 0.2, 0.7, -0.9, 1.3, -2.6, 3.7, 1e-20, -1e-38, 0.001, -0.001], np.float32
)
ATAN2_Y = np.array([0.0, -0.0, 1.0, -1.0, 3.25, -3.25, 1e-38, 100.0, 0.5, -0.0], np.float32)
ATAN2_X = np.array([1.0, -1.0, -2.0, 2.0, 0.0, -0.0, 1e-38, 1e20, -0.25, -0.0], np.float32)
FMOD_X = np.array([5.5, -5.5, 7.0, -7.0, 0.0, 3.25, 100.0, 1e20, -0.75, 9.0], np.float32)
FMOD_Y = np.array([2.0, 2.0, -3.0, 3.0, 1.0, 0.5, 7.0, 3.3, 0.25, -4.5], np.float32)
# nextafter steps in float32: a float64 step is finer than the float32 spacing the device returns
NEXT_X = np.array([1.0, -1.0, 3.25, -3.25, 100.0, 1e20, 1e-38, -0.5, 3.25, 9.0], np.float32)
NEXT_Y = np.array([2.0, -2.0, 3.0, -4.0, 99.0, 0.0, 1e-30, -0.75, 3.25, 9.5], np.float32)


# The tolerance of each function is the larger vendor figure its docstring states, so one bound holds on every device.
def test_asin_matches_numpy_on_every_device() -> None:
    _check_float(asin_each, "asin", np.arcsin, [UNIT], ulps=4)


def test_acos_matches_numpy_on_every_device() -> None:
    _check_float(acos_each, "acos", np.arccos, [UNIT], ulps=4)


def test_atan_matches_numpy_on_every_device() -> None:
    _check_float(atan_each, "atan", np.arctan, [BOUNDED], ulps=5)


def test_atan2_matches_numpy_on_every_device() -> None:
    _check_float(atan2_each, "atan2", np.arctan2, [ATAN2_Y, ATAN2_X], ulps=6)


def test_sinh_matches_numpy_on_every_device() -> None:
    _check_float(sinh_each, "sinh", np.sinh, [BOUNDED], ulps=4)


def test_cosh_matches_numpy_on_every_device() -> None:
    _check_float(cosh_each, "cosh", np.cosh, [BOUNDED], ulps=4)


def test_asinh_matches_numpy_on_every_device() -> None:
    _check_float(asinh_each, "asinh", np.arcsinh, [BOUNDED], ulps=4)


def test_acosh_matches_numpy_on_every_device() -> None:
    _check_float(acosh_each, "acosh", np.arccosh, [ABOVE_ONE], ulps=4)


def test_atanh_matches_numpy_on_every_device() -> None:
    _check_float(atanh_each, "atanh", np.arctanh, [OPEN_UNIT], ulps=5)


def _reduced_pi(x: np.ndarray, function: str) -> np.ndarray:
    """The reference of sinpi, cospi and tanpi, which shares no formula with a device: x is reduced exactly modulo 2
    (fmod is exact in float64) into [-1, 1], then sin or cos of pi * r is taken in float64. The exact values at the
    integers (sin 0, the cos values 1 and -1) and at the half integers (cos 0) are set, not computed. tan has poles at
    the half integers, which are not compared, so tan takes the quotient of the two references and leaves the poles as
    they are."""
    r = np.fmod(np.asarray(x, np.float64), 2.0)
    r = np.where(r > 1.0, r - 2.0, np.where(r < -1.0, r + 2.0, r))
    whole, half = (r == 0.0) | (np.abs(r) == 1.0), np.abs(r) == 0.5  # exact tests: a near integer is not an integer
    if function == "sin":
        value = np.sin(np.pi * r)
        value[whole] = np.copysign(0.0, r[whole])  # sin(pi * -1) is -0.0, as the reference of the sign of zero requires
    else:
        value = np.cos(np.pi * r)
        value[half] = 0.0
        value[np.abs(r) == 1.0] = -1.0
        value[r == 0.0] = 1.0
    if function == "tan":
        return _reduced_pi(x, "sin") / _reduced_pi(x, "cos")
    return value


def test_sinpi_matches_the_reduced_reference_on_every_device() -> None:
    """The reference reduces x exactly modulo 2 and takes sin(pi * r) in float64 (_reduced_pi), not the device's
    formula."""
    _check_float(sinpi_each, "sinpi", lambda x: _reduced_pi(x, "sin"), [FINITE_ARGUMENTS], ulps=4)


def test_cospi_matches_the_reduced_reference_on_every_device() -> None:
    """The reference reduces x exactly modulo 2 and takes cos(pi * r) in float64, with exact values at the half
    integers."""
    _check_float(cospi_each, "cospi", lambda x: _reduced_pi(x, "cos"), [FINITE_ARGUMENTS], ulps=4)


def test_sinpi_has_period_two_on_every_device() -> None:
    """sinpi(x + 2) equals sinpi(x) to 1e-6 absolute for |x| < 8, where x and x + 2 are exact in float32 and
    pi * (x + 2) still rounds at a spacing below 1e-6. The bound is absolute, because the values near zero have no
    relative accuracy to compare: their argument rounds at the spacing of the larger argument, and a signed zero is
    equal to zero."""
    x = FINITE_ARGUMENTS[np.abs(FINITE_ARGUMENTS) < 8.0].astype(np.float32)
    for device in krn.devices():
        first = np.zeros(x.size, np.float32)
        second = np.zeros(x.size, np.float32)
        sinpi_each[device](x, first, launch=Items(x.size))
        sinpi_each[device](x + np.float32(2.0), second, launch=Items(x.size))
        worst = float(np.max(np.abs(second.astype(np.float64) - first.astype(np.float64))))
        assert worst <= 1e-6, f"sinpi period two on {device.target.arch}: worst absolute difference {worst}"


def test_tanpi_matches_the_reduced_reference_on_every_device() -> None:
    """Apple's air.tanpi is held to 6 ulp and the NVIDIA composite sinpi / cospi to 4 ulp, each its docstring's bound.
    The half integers are poles, which the docstring leaves unmeasured, so they are not compared."""
    keep = np.fmod(FINITE_ARGUMENTS.astype(np.float64), 1.0) != 0.5
    for device in krn.devices():
        ulps = 6 if isinstance(device.target, Apple) else 4
        out = np.zeros(FINITE_ARGUMENTS.size, np.float32)
        tanpi_each[device](FINITE_ARGUMENTS, out, launch=Items(out.size))
        expected = _expected(lambda x: _reduced_pi(x, "tan"), (FINITE_ARGUMENTS,), _flags(device, "tanpi"))
        _assert_within_ulps(out[keep], expected[keep], ulps, f"tanpi on {device.target.arch}")


def test_fmod_matches_numpy_on_every_device() -> None:
    """Exact in IEEE: the sign follows the dividend, as C's fmod and Python's math.fmod give it."""
    _check_float(fmod_each, "fmod", np.fmod, [FMOD_X, FMOD_Y], ulps=0)


def test_nextafter_matches_numpy_on_every_device() -> None:
    """Exact in IEEE: the float32 neighbor of x toward y, and y itself when x equals y."""
    _check_float(
        nextafter_each,
        "nextafter",
        lambda x, y: np.nextafter(x.astype(np.float32), y.astype(np.float32)),
        [NEXT_X, NEXT_Y],
        ulps=0,
    )


def test_pow_matches_numpy_on_every_device() -> None:
    """Subnormal bases and exponents are kept: the device flushes them to zero and so does the expected value, from the
    flags its table names for pow."""
    _check_float(pow_each, "pow", np.power, [BOUNDED, _rolled(BOUNDED, 5)], ulps=2)


def test_fma_flushes_a_subnormal_product_input_on_every_device() -> None:
    """fma(1e-40, 1e20, 0) is 1e-20 exactly, but the device flushes the subnormal input, so it returns zero."""
    a = np.array([1e-40, -1e-40, 1e-38], np.float32)
    b = np.full(3, 1e20, np.float32)
    c = np.zeros(3, np.float32)
    _check_float(fma_each, "fma", lambda x, y, z: x * y + z, [a, b, c], ulps=1)


def test_sub_flushes_a_subnormal_input_on_every_device() -> None:
    """sub(1e-40, 0) is 1e-40 exactly, but the device flushes the subnormal input, so it returns zero."""
    a = np.array([1e-40, -1e-40, 1e-38], np.float32)
    b = np.zeros(3, np.float32)
    _check_float(sub_each, "sub", lambda x, y: x - y, [a, b], ulps=1)


def unchecked(value):
    """The value itself, unannotated: a refusal probe passes a value the checker would reject, so krn refuses it."""
    return value


@kernel
def ldexp_float_exponent(x: Vector[T.f32], e: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.ldexp(x[i], e[i])


def test_a_float_exponent_of_ldexp_is_refused_by_name_on_every_device() -> None:
    """Two routes reach the refusal: the argument check ("cannot use f32 as argument `exponent` of type i32") on some
    targets, and the operation's own check ("ldexp takes an i32 exponent") on others. Each names the argument, the i32
    type and the remedy `.to(T.i32)`, which is what the test asserts."""
    expected = r"(ldexp takes an i32 exponent|cannot use f32 as argument `exponent` of type i32)"
    for device in krn.devices():
        with pytest.raises(CaptureError, match=expected) as refused:
            capture(ldexp_float_exponent, target=device)
        assert "i32" in str(refused.value) and "convert it with .to(T.i32)" in str(refused.value), str(refused.value)


@kernel
def exp_flush_probe(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


@kernel
def isfinite_flush_probe(x: Vector[T.f32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.isfinite(x[i])


def test_a_libm_function_a_target_flushes_warns_by_name_on_every_device() -> None:
    """A flush the table names is read from the call's operation, whatever node the lowering builds. The check runs
    where the kernel compiles for a device, so the probe is launched on each one."""
    x = np.array([1e-40, 1.0], np.float32)
    for device in krn.devices():
        if "exp" not in (device.target.denormal_flushes or {}):
            continue
        with pytest.warns(PrecisionWarning, match="exp flushes float32 subnormal"):
            exp_flush_probe[device](x, np.zeros(x.size, np.float32), launch=Items(x.size))


def test_an_exact_predicate_does_not_inherit_a_flush_warning_on_every_device() -> None:
    """isfinite(x) is `x - x == 0`, which a flush cannot change, so no compare or subtraction warning is raised."""
    x = np.array([1e-40, -1e-40, 1.0], np.float32)
    for device in krn.devices():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = np.zeros(x.size, np.bool_)
            isfinite_flush_probe[device](x, out, launch=Items(x.size))
        np.testing.assert_array_equal(out, np.isfinite(x))
        flushes = [str(w.message) for w in caught if issubclass(w.category, PrecisionWarning)]
        assert not any(name in message for message in flushes for name in ("compare", "sub ")), flushes
