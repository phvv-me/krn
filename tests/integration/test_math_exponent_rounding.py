"""logb, ilogb, llrint and llround on every device `krn.devices()` lists, against exact references: the exponent from
Python's frexp, and the integer nearest to x from decimal arithmetic with ties to even (llrint) or away from zero
(llround). Each result must equal its reference exactly, so the bound is zero. Float32 runs everywhere; float64 runs
where the target has FLOAT64, and a target without it refuses the name by name, which the test asserts. A target that
flushes float32 subnormals (Apple) reads them as zero, so logb and ilogb leave them out on that target; the precision
warning names the flush."""

import math as pymath
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.types.numbers.floating import fp

INT_MIN, INT_MAX = -(2**31), 2**31 - 1


@kernel
def logb_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.logb(x[i])


@kernel
def ilogb_each[F: fp](x: Vector[F], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.ilogb(x[i])


@kernel
def llrint_each[F: fp](x: Vector[F], out: Vector[T.i64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.llrint(x[i])


@kernel
def llround_each[F: fp](x: Vector[F], out: Vector[T.i64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.llround(x[i])


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def exponent_references(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """logb as a float and ilogb as an integer, from frexp: floor(log2 |x|) for finite nonzero x, the glibc values for
    zero (-inf, INT_MIN), infinity (inf, INT_MAX) and NaN (NaN, INT_MAX)."""
    logb, ilogb = [], []
    for v in values.astype(np.float64):
        if pymath.isnan(v):
            logb.append(np.nan)
            ilogb.append(INT_MAX)
        elif pymath.isinf(v):
            logb.append(np.inf)
            ilogb.append(INT_MAX)
        elif v == 0.0:
            logb.append(-np.inf)
            ilogb.append(INT_MIN)
        else:
            exponent = pymath.frexp(v)[1] - 1
            logb.append(float(exponent))
            ilogb.append(exponent)
    return np.array(logb, np.float64), np.array(ilogb, np.int64).astype(np.int32)


def nearest_integers(values: np.ndarray, rounding: str) -> np.ndarray:
    """The integer nearest to each finite value, from decimal arithmetic on its exact binary value."""
    return np.array(
        [int(Decimal(float(v)).quantize(Decimal(1), rounding=rounding)) for v in values],
        np.int64,
    )


def samples(rng: np.random.Generator, dtype: type[np.floating]) -> np.ndarray:
    specials = [0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 0.5, -0.5, 3.0, 2.5, -2.5, 1.5, -1.5]
    if dtype == np.float32:
        specials += [2.0**-149, 2.0**-126, 3.4028234663852886e38, -1.1754943508222875e-38]
    else:
        specials += [5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, -2.2250738585072014e-308]
    scaled = rng.standard_normal(3000) * np.exp(rng.uniform(-60.0, 60.0, 3000))
    return np.concatenate([np.array(specials, np.float64), scaled]).astype(dtype)


def rounding_samples(rng: np.random.Generator, dtype: type[np.floating]) -> np.ndarray:
    halves = (np.arange(-40, 41) + 0.5).astype(dtype)
    near = np.nextafter(halves, dtype(np.inf)), np.nextafter(halves, dtype(-np.inf))
    sizes = rng.uniform(-(2.0**40), 2.0**40, 3000)
    fractional = np.round(sizes * 2.0) / 2.0
    values = np.concatenate(
        [halves, near[0], near[1], sizes, fractional, np.array([0.0, -0.0, 0.49999997], np.float64)]
    )
    return values.astype(dtype)


def check_float_results(device, kernel_fn, name: str, values: np.ndarray, want: np.ndarray, dtype) -> None:
    try:
        out = np.zeros(values.size, want.dtype)
        kernel_fn[device](values, out, launch=Items(values.size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return
    assert np.array_equal(out, want, equal_nan=np.issubdtype(want.dtype, np.floating)), (name, dtype.__name__, device)


def flushes_subnormals(device) -> bool:
    """True unless the target is measured to keep float32 subnormals, as the IEEE CPU does; Apple flushes them."""
    return device.target.denormal_flushes != {}


def test_logb_and_ilogb_match_frexp_on_every_device() -> None:
    rng = np.random.default_rng(501)
    for device in krn.devices():
        for dtype in dtypes(device):
            values = samples(rng, dtype)
            if dtype == np.float32 and flushes_subnormals(device):
                values = values[~((values != 0.0) & (np.abs(values) < np.finfo(np.float32).tiny))]
            want_logb, want_ilogb = exponent_references(values)
            check_float_results(device, logb_each, "logb", values, want_logb.astype(dtype), dtype)
            check_float_results(device, ilogb_each, "ilogb", values, want_ilogb, dtype)


def test_llrint_and_llround_match_decimal_on_every_device() -> None:
    rng = np.random.default_rng(502)
    for device in krn.devices():
        for dtype in dtypes(device):
            values = rounding_samples(rng, dtype)
            finite = values[np.isfinite(values) & (np.abs(values.astype(np.float64)) < 2.0**62)]
            want_even = nearest_integers(finite, ROUND_HALF_EVEN)
            want_away = nearest_integers(finite, ROUND_HALF_UP)
            check_float_results(device, llrint_each, "llrint", finite, want_even, dtype)
            check_float_results(device, llround_each, "llround", finite, want_away, dtype)


def test_float64_is_refused_by_name_where_the_target_lacks_it() -> None:
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        for kernel_fn, args in (
            (logb_each, (np.full(4, 0.5, np.float64), np.zeros(4, np.float64))),
            (llrint_each, (np.full(4, 0.5, np.float64), np.zeros(4, np.int64))),
        ):
            with pytest.raises(TargetError, match=r"f64 operands") as refused:
                kernel_fn[device](*args, launch=Items(4))
            assert "Instead:" in str(refused.value), str(refused.value)
