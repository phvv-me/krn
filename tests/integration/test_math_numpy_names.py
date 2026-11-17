"""NumPy's elementwise names on every device `krn.devices()` lists, each against NumPy over the same inputs: signed
zeros, infinities, NaN, the largest finite floats, a seeded grid and, where the target keeps denormals, subnormals.

Float32 runs everywhere; float64 runs where the target has FLOAT64 and is refused by name where it lacks it. A target
that lacks a portable route for a name refuses it by name, and the test asserts that refusal, never a numeric result.
A target that flushes float32 subnormals (a non-empty `denormal_flushes`) gets no subnormal rows: its flush is stated in
each docstring. A target with no measured flush (None) is checked as IEEE, so its card round is the proof."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import frexp, modf, sincos
from krn.types.numbers.floating import fp

EDGES = {
    np.float32: [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 3.5, 6.0, 1e-30, -1e-30, 1e30, 3.4028235e38, -3.4028235e38],
    np.float64: [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -2.5,
        3.5,
        6.0,
        1e-30,
        -1e-30,
        1e30,
        1.7976931348623157e308,
        -1.7976931348623157e308,
    ],
}
SUBNORMAL = {
    np.float32: [1e-40, -1e-40, 1.4e-45, 1.1e-38, -6e-39, 2.0**-130],
    np.float64: [5e-324, -1e-310, 1.1e-308, -2.2e-320],
}
SPECIALS = [np.inf, -np.inf, np.nan]
INTEGERS = np.array([0, 1, -1, 2, 12, -18, 100, 97, 1024, 2**31 - 1, -(2**31) + 2, 9], np.int32)
PAIR_VALUES = np.array([0, 1, -1, 2, 12, -18, 100, 97, 1024, 9, 2**31 - 1], np.int32)


def flushes(device) -> bool:
    return bool(device.target.denormal_flushes)


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def grid(device, dtype) -> np.ndarray:
    """Edges, specials and a seeded grid of log-spread magnitudes, plus the subnormals where the target keeps them."""
    rng = np.random.default_rng(2026)
    scale = np.exp(rng.uniform(-30, 30, 4096))
    values = np.concatenate([EDGES[dtype], SPECIALS, rng.standard_normal(4096) * scale]).astype(dtype)
    return values if flushes(device) else np.concatenate([values, np.array(SUBNORMAL[dtype], dtype)])


@kernel
def sign_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sign(x[i])


@kernel
def sign_int_each(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sign(x[i])


@kernel
def square_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.square(x[i])


@kernel
def conjugate_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.conjugate(x[i])


@kernel
def fabs_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fabs(x[i])


@kernel
def rint_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.rint(x[i])


@kernel
def isinf_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.where(math.isinf(x[i]), 1.0, 0.0)


@kernel
def signbit_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.where(math.signbit(x[i]), 1.0, 0.0)


@kernel
def spacing_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.spacing(x[i])


@kernel
def heaviside_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.heaviside(x[i], 0.5)


@kernel
def degrees_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.degrees(x[i])


@kernel
def radians_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.radians(x[i])


@kernel
def logaddexp_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.logaddexp(x[i], y[i])


@kernel
def logaddexp2_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.logaddexp2(x[i], y[i])


@kernel
def float_power_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.float_power(x[i], y[i])


@kernel
def fmax_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fmax(x[i], y[i])


@kernel
def fmin_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fmin(x[i], y[i])


@kernel
def frexp_each[F: fp](x: Vector[F], mantissa: Vector[F], exponent: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        m, e = frexp(x[i])
        mantissa[i] = m
        exponent[i] = e


@kernel
def modf_each[F: fp](x: Vector[F], fraction: Vector[F], whole: Vector[F]) -> None:
    for i in items(x.shape[0]):
        f, w = modf(x[i])
        fraction[i] = f
        whole[i] = w


@kernel
def sincos_each[F: fp](x: Vector[F], sine: Vector[F], cosine: Vector[F]) -> None:
    for i in items(x.shape[0]):
        s, c = sincos(x[i])
        sine[i] = s
        cosine[i] = c


@kernel
def gcd_each(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gcd(a[i], b[i])


@kernel
def lcm_each(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.lcm(a[i], b[i])


def launched(device, kernel_fn, name: str, *arrays: np.ndarray) -> bool:
    """Launch over the first array. True when it ran; False when the target refuses `name` by name, which is checked to
    name the feature and its way out. No numeric result is claimed for a refused name."""
    try:
        kernel_fn[device](*arrays, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return False
    return True


def _exact(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    assert np.array_equal(actual, expected, equal_nan=True), (label, actual[:8], expected[:8])


def _close(actual: np.ndarray, expected: np.ndarray, label: str, dtype: type[np.floating], ulps: int = 128) -> None:
    tolerance = ulps * np.finfo(dtype).eps
    assert np.allclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True), (
        label,
        actual[:8],
        expected[:8],
    )


def _pairs() -> tuple[np.ndarray, np.ndarray]:
    return np.repeat(PAIR_VALUES, PAIR_VALUES.size), np.tile(PAIR_VALUES, PAIR_VALUES.size)


def test_sign_square_conjugate_fabs_and_rint_match_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            out = np.zeros_like(x)
            checks = (
                (sign_each, "sign", np.sign(x)),
                (square_each, "square", np.square(x)),
                (conjugate_each, "conjugate", x),
                (fabs_each, "fabs", np.fabs(x)),
                (rint_each, "rint", np.rint(x)),
            )
            for fn, name, expected in checks:
                if launched(device, fn, name, x, out):
                    _exact(out, expected, f"{name} {dtype.__name__}")
        ints = np.array(INTEGERS)
        out_ints = np.zeros_like(ints)
        if launched(device, sign_int_each, "sign", ints, out_ints):
            assert np.array_equal(out_ints, np.sign(ints)), ("integer sign", out_ints)


def test_isinf_and_signbit_match_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            out = np.zeros_like(x)
            if launched(device, isinf_each, "isinf", x, out):
                _exact(out, np.isinf(x).astype(dtype), f"isinf {dtype.__name__}")
            if launched(device, signbit_each, "signbit", x, out):
                _exact(out, np.signbit(x).astype(dtype), f"signbit {dtype.__name__}")


def test_spacing_matches_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            if flushes(device):  # a gap below the normal range is a subnormal result, which this target flushes
                x = x[(np.abs(x) >= 2.0**-100) | ~np.isfinite(x)]
            out = np.zeros_like(x)
            if launched(device, spacing_each, "spacing", x, out):
                _exact(out, np.spacing(x), f"spacing {dtype.__name__}")


def test_heaviside_matches_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            out = np.zeros_like(x)
            if launched(device, heaviside_each, "heaviside", x, out):
                _exact(out, np.heaviside(x, dtype(0.5)), f"heaviside {dtype.__name__}")


def test_angle_conversions_match_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            out = np.zeros_like(x)
            if launched(device, degrees_each, "degrees", x, out):
                _close(out, np.degrees(x.astype(np.float64)).astype(dtype), "degrees", dtype, ulps=8)
            if launched(device, radians_each, "radians", x, out):
                _close(out, np.radians(x.astype(np.float64)).astype(dtype), "radians", dtype, ulps=8)


def test_logaddexp_pairs_match_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            y = np.random.default_rng(7).permutation(x)
            out = np.zeros_like(x)
            if launched(device, logaddexp_each, "logaddexp", x, y, out):
                expected = np.logaddexp(x.astype(np.float64), y.astype(np.float64)).astype(dtype)
                _close(out, expected, "logaddexp", dtype)
            if launched(device, logaddexp2_each, "logaddexp2", x, y, out):
                expected = np.logaddexp2(x.astype(np.float64), y.astype(np.float64)).astype(dtype)
                _close(out, expected, "logaddexp2", dtype)


def test_float_power_matches_numpy_on_positive_bases_on_every_device() -> None:
    rng = np.random.default_rng(11)
    for device in krn.devices():
        for dtype in dtypes(device):
            base = rng.uniform(0.1, 10.0, 4096).astype(dtype)
            power = rng.uniform(-5.0, 5.0, 4096).astype(dtype)
            out = np.zeros_like(base)
            if launched(device, float_power_each, "float_power", base, power, out):
                expected = np.power(base.astype(np.float64), power.astype(np.float64)).astype(dtype)
                _close(out, expected, "float_power", dtype, ulps=512)


def test_fmax_and_fmin_follow_ieee_maxnum_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            y = np.random.default_rng(13).permutation(x)
            out = np.zeros_like(x)
            if launched(device, fmax_each, "fmax", x, y, out):
                _exact(out, np.fmax(x, y), f"fmax {dtype.__name__}")  # zeros of opposite sign compare equal
            if launched(device, fmin_each, "fmin", x, y, out):
                _exact(out, np.fmin(x, y), f"fmin {dtype.__name__}")


def test_frexp_matches_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            mantissa = np.zeros_like(x)
            exponent = np.zeros(x.size, np.int32)
            if launched(device, frexp_each, "frexp", x, mantissa, exponent):
                ref_m, ref_e = np.frexp(x)
                _exact(mantissa, ref_m, f"frexp mantissa {dtype.__name__}")
                assert np.array_equal(exponent, ref_e), ("frexp exponent", exponent[:8], ref_e[:8])


def test_modf_matches_numpy_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            fraction = np.zeros_like(x)
            whole = np.zeros_like(x)
            if launched(device, modf_each, "modf", x, fraction, whole):
                ref_f, ref_w = np.modf(x)
                _exact(fraction, ref_f, f"modf fraction {dtype.__name__}")
                _exact(whole, ref_w, f"modf whole {dtype.__name__}")


def test_sincos_matches_numpy_on_bounded_arguments_on_every_device() -> None:
    rng = np.random.default_rng(17)
    for device in krn.devices():
        for dtype in dtypes(device):
            x = rng.uniform(-100.0, 100.0, 4096).astype(dtype)
            sine = np.zeros_like(x)
            cosine = np.zeros_like(x)
            if launched(device, sincos_each, "sincos", x, sine, cosine):
                _close(sine, np.sin(x.astype(np.float64)).astype(dtype), "sin", dtype)
                _close(cosine, np.cos(x.astype(np.float64)).astype(dtype), "cos", dtype)


def test_gcd_and_lcm_match_numpy_on_every_device() -> None:
    a, b = _pairs()
    small = (np.abs(a) < 10_000) & (np.abs(b) < 10_000)  # the lcm of larger pairs wraps, as NumPy's does
    for device in krn.devices():
        out = np.zeros_like(a)
        if launched(device, gcd_each, "gcd", a, b, out):
            assert np.array_equal(out, np.gcd(a, b)), ("gcd", out[:8], np.gcd(a, b)[:8])
        lcm_out = np.zeros(int(small.sum()), np.int32)
        if launched(device, lcm_each, "lcm", a[small], b[small], lcm_out):
            assert np.array_equal(lcm_out, np.lcm(a[small], b[small])), "lcm"


@pytest.mark.parametrize("name", ["sign", "square", "spacing", "frexp", "logaddexp", "fmax"])
def test_float64_is_refused_by_name_where_the_target_lacks_it(name: str) -> None:
    kernels = {
        "sign": (sign_each, 1),
        "square": (square_each, 1),
        "spacing": (spacing_each, 1),
        "frexp": (frexp_each, 2),
        "logaddexp": (logaddexp_each, 1),
        "fmax": (fmax_each, 1),
    }
    fn, outputs = kernels[name]
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        x = np.ones(4, np.float64)
        inputs = [x] * (2 if name in ("logaddexp", "fmax") else 1)
        outs = [np.zeros(4, np.int32 if name == "frexp" and i == 1 else np.float64) for i in range(outputs)]
        with pytest.raises(TargetError, match=r"is not available on .*: f64 operands") as refused:
            fn[device](*inputs, *outs, launch=Items(4))
        assert "Instead:" in str(refused.value), str(refused.value)


@kernel
def isfinite_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.where(math.isfinite(x[i]), 1.0, 0.0)


def test_isfinite_matches_numpy_on_the_scalar_path_on_every_device() -> None:
    for device in krn.devices():
        for dtype in dtypes(device):
            x = grid(device, dtype)
            out = np.zeros_like(x)
            if launched(device, isfinite_each, "isfinite", x, out):
                _exact(out, np.isfinite(x).astype(dtype), f"isfinite {dtype.__name__}")
