"""The composites of `krn.math` that Metal lacks, against Python's float64 libm on every device `krn.devices()` lists.

Hypothesis draws float32 operands across each function's domain, with the specials (zeros, infinities and NaN) among
them and no subnormals, since a device flushes float32 subnormals. Each result must match the float64 reference: the
specials exactly, and every other result within the maximum ULP measured on the M4 Pro over the exhaustive sweep.
"""

import math
from collections.abc import Callable

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import krn
from krn import Items, Vector, items, kernel
from krn import math as kmath
from krn import types as T
from krn.facts.targets import Flush, Target

BOUND = {"cbrt": 1.0, "expm1": 4.6, "log1p": 4.0, "erf": 2.0, "erfc": 5.5, "hypot": 2.0}  # measured max ULP, rounded up


@kernel
def cbrt_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.cbrt(x[i])


@kernel
def expm1_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.expm1(x[i])


@kernel
def log1p_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.log1p(x[i])


@kernel
def erf_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.erf(x[i])


@kernel
def erfc_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.erfc(x[i])


@kernel
def hypot_of(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.hypot(x[i], y[i])


FLOAT32_OVERFLOW = float(2.0**128 - 2.0**103)  # the smallest float64 that rounds to infinity in float32


def operands(low: float, high: float) -> st.SearchStrategy[float]:
    """Finite normal float32 values in [low, high], with zeros, infinities and NaN."""
    finite = st.floats(float(np.float32(low)), float(np.float32(high)), width=32, allow_subnormal=False)
    return finite | st.sampled_from([0.0, -0.0, math.inf, -math.inf, math.nan])


def reference(function: Callable[[float], float], values: list[float]) -> np.ndarray:
    """The float64 libm value of each operand; a domain error is NaN, as the device returns it."""
    out = []
    for value in values:
        try:
            out.append(function(value))
        except ValueError:
            out.append(math.nan)
    return np.array(out, np.float64)


def assert_matches(name: str, got: np.ndarray, want: np.ndarray) -> None:
    """Specials exactly, including the sign of zero; every other result within the bound in ULP of float32."""
    nan = np.isnan(want)
    assert np.isnan(got[nan]).all(), (name, got[nan], want[nan])
    special = ~nan & (np.isinf(want) | (want == 0))
    assert np.array_equal(got[special], want[special]), (name, got[special], want[special])
    assert np.array_equal(np.signbit(got[special]), np.signbit(want[special])), (name, got[special], want[special])
    overflow = ~nan & ~special & (np.abs(want) >= FLOAT32_OVERFLOW)
    assert np.array_equal(got[overflow], np.copysign(np.inf, want[overflow])), (name, got[overflow], want[overflow])
    finite = ~nan & ~special & ~overflow
    ulps = np.abs(got[finite] - want[finite]) / np.spacing(np.abs(want[finite].astype(np.float32)))
    worst = ulps.argmax() if ulps.size else 0
    assert ulps.max(initial=0.0) <= BOUND[name], (name, ulps.max(), got[finite][worst], want[finite][worst])


@settings(max_examples=40, deadline=None)
@given(st.lists(operands(-math.inf, math.inf), min_size=1, max_size=128))
def test_cbrt_matches_the_float64_cube_root_on_every_device(values: list[float]) -> None:
    x = np.array(values, np.float32)
    want = reference(math.cbrt, values)
    for device in krn.devices():
        out = np.zeros_like(x)
        cbrt_of[device](x, out, launch=Items(x.size))
        assert_matches("cbrt", out.astype(np.float64), want)


def _flushes_float32_subnormals(target: Target) -> bool:
    """Whether the target's facts say its multiply flushes float32 subnormal operands (`denormal_flushes`); a target
    left unmeasured claims nothing, so it keeps them."""
    return Flush.INPUT in (target.denormal_flushes or {}).get("mul", Flush(0))


def test_cbrt_of_a_subnormal_is_a_signed_zero_where_float32_flushes_else_its_root_on_every_device() -> None:
    x = np.array([1e-40, -1e-40, 5e-45, -5e-45], np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        cbrt_of[device](x, out, launch=Items(x.size))
        if _flushes_float32_subnormals(device.target):
            assert np.array_equal(out, np.zeros_like(x)), (device, out)
            assert np.array_equal(np.signbit(out), np.signbit(x)), (device, out)
        else:
            assert_matches("cbrt", out.astype(np.float64), reference(math.cbrt, x.astype(np.float64).tolist()))


@settings(max_examples=40, deadline=None)
@given(st.lists(operands(-120.0, 120.0), min_size=1, max_size=128))
def test_expm1_matches_the_float64_exponential_minus_one_on_every_device(values: list[float]) -> None:
    x = np.array(values, np.float32)
    want = reference(math.expm1, values)
    for device in krn.devices():
        out = np.zeros_like(x)
        expm1_of[device](x, out, launch=Items(x.size))
        assert_matches("expm1", out.astype(np.float64), want)


@settings(max_examples=40, deadline=None)
@given(st.lists(operands(-1.0, 1e30), min_size=1, max_size=128))
def test_log1p_matches_the_float64_logarithm_of_one_plus_x_on_every_device(values: list[float]) -> None:
    x = np.array(values, np.float32)
    want = reference(lambda v: -math.inf if v == -1.0 else math.log1p(v), values)
    for device in krn.devices():
        out = np.zeros_like(x)
        log1p_of[device](x, out, launch=Items(x.size))
        assert_matches("log1p", out.astype(np.float64), want)


@settings(max_examples=40, deadline=None)
@given(st.lists(operands(-6.0, 6.0), min_size=1, max_size=128))
def test_erf_matches_the_float64_error_function_on_every_device(values: list[float]) -> None:
    x = np.array(values, np.float32)
    want = reference(math.erf, values)
    for device in krn.devices():
        out = np.zeros_like(x)
        erf_of[device](x, out, launch=Items(x.size))
        assert_matches("erf", out.astype(np.float64), want)


@settings(max_examples=40, deadline=None)
@given(st.lists(operands(-6.0, 8.5), min_size=1, max_size=128))
def test_erfc_matches_the_float64_complementary_error_function_on_every_device(values: list[float]) -> None:
    x = np.array(values, np.float32)
    want = reference(math.erfc, values)
    for device in krn.devices():
        out = np.zeros_like(x)
        erfc_of[device](x, out, launch=Items(x.size))
        assert_matches("erfc", out.astype(np.float64), want)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(operands(-1e18, 1e18), operands(-1e18, 1e18)), min_size=1, max_size=128))
def test_hypot_matches_the_float64_length_on_every_device(pairs: list[tuple[float, float]]) -> None:
    a = np.array([p for p, _ in pairs], np.float32)
    b = np.array([q for _, q in pairs], np.float32)
    want = np.array([math.hypot(p, q) for p, q in zip(a.tolist(), b.tolist(), strict=True)], np.float64)
    for device in krn.devices():
        out = np.zeros_like(a)
        hypot_of[device](a, b, out, launch=Items(a.size))
        assert_matches("hypot", out.astype(np.float64), want)
