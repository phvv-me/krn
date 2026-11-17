"""The cumulative distribution functions of `krn.math` (binomial, chi-square, F, gamma, negative binomial, Poisson and
Student t, with their complements) on every device `krn.devices()` lists, against scipy.special over grids of float32
inputs. The float32 bounds are the larger of the worst errors measured on apple_m4 and on neon over these grids, on
math-b's current gamma and beta functions (re-measured after math-b's last change), so they tighten when gamma_beta
does. A device with 64-bit floats also runs each grid in float64 against the relative gate of 1e-11; results below the
smallest normal float64 are compared absolutely, because the reference underflows there. A device without 64-bit floats
asserts the named refusal.

Status: the last run passed on every device: float32 on apple_m4 and neon at these bounds, and float64 on neon under the
relative gate with the underflow exemption. The float64 bdtr failure on neon recorded earlier is resolved by math-b's
current betaincc; re-run after any change to gamma_beta.
"""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

F32_TINY = float(np.finfo(np.float32).tiny)
F64_RELATIVE = 1e-11  # a gate that catches a wrong formula; the measured float64 bound waits for a card round
F64_TINY = 2.2250738585072014e-308  # the smallest normal float64: below it the reference underflows to zero
P = np.unique(np.concatenate([np.linspace(0, 1, 101), [1e-6, 1 - 1e-6, 1e-3, 0.999]])).astype(np.float32)
K = np.arange(-1, 61, dtype=np.float32)
N = np.arange(1, 61, dtype=np.float32)
X = np.unique(np.concatenate([np.logspace(-6, 3, 200), np.linspace(0, 60, 241)])).astype(np.float32)
DFN = np.array([1, 2, 5, 10, 50], np.float32)
DFS = np.array([0.5, 1, 2, 3, 10, 50, 200], np.float32)
RATE = np.array([0.1, 0.5, 1, 2.5, 10], np.float32)
SHAPE = np.array([0.5, 1, 3, 20], np.float32)
MEAN = np.array([0.1, 1, 5, 30, 100], np.float32)
T_GRID = np.linspace(-10, 10, 401).astype(np.float32)
KPOIS = np.arange(0, 51, dtype=np.float32)
NBIN_K = np.arange(0, 31, dtype=np.float32)
NBIN_N = np.array([1, 3, 10], np.float32)


def _grid(*axes: np.ndarray) -> tuple[np.ndarray, ...]:
    """The flattened float32 meshgrid of the axes."""
    return tuple(m.ravel().astype(np.float32) for m in np.meshgrid(*axes, indexing="ij"))


@kernel
def bdtr_each[F: T.fp](k: Vector[F], n: Vector[F], p: Vector[F], out: Vector[F]) -> None:
    for i in items(k.shape[0]):
        out[i] = math.bdtr(k[i], n[i], p[i])


@kernel
def bdtrc_each[F: T.fp](k: Vector[F], n: Vector[F], p: Vector[F], out: Vector[F]) -> None:
    for i in items(k.shape[0]):
        out[i] = math.bdtrc(k[i], n[i], p[i])


@kernel
def chdtr_each[F: T.fp](v: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(v.shape[0]):
        out[i] = math.chdtr(v[i], x[i])


@kernel
def chdtrc_each[F: T.fp](v: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(v.shape[0]):
        out[i] = math.chdtrc(v[i], x[i])


@kernel
def fdtr_each[F: T.fp](a: Vector[F], b: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fdtr(a[i], b[i], x[i])


@kernel
def fdtrc_each[F: T.fp](a: Vector[F], b: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fdtrc(a[i], b[i], x[i])


@kernel
def gdtr_each[F: T.fp](a: Vector[F], b: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gdtr(a[i], b[i], x[i])


@kernel
def gdtrc_each[F: T.fp](a: Vector[F], b: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gdtrc(a[i], b[i], x[i])


@kernel
def nbdtr_each[F: T.fp](k: Vector[F], n: Vector[F], p: Vector[F], out: Vector[F]) -> None:
    for i in items(k.shape[0]):
        out[i] = math.nbdtr(k[i], n[i], p[i])


@kernel
def nbdtrc_each[F: T.fp](k: Vector[F], n: Vector[F], p: Vector[F], out: Vector[F]) -> None:
    for i in items(k.shape[0]):
        out[i] = math.nbdtrc(k[i], n[i], p[i])


@kernel
def pdtr_each[F: T.fp](k: Vector[F], m: Vector[F], out: Vector[F]) -> None:
    for i in items(k.shape[0]):
        out[i] = math.pdtr(k[i], m[i])


@kernel
def pdtrc_each[F: T.fp](k: Vector[F], m: Vector[F], out: Vector[F]) -> None:
    for i in items(k.shape[0]):
        out[i] = math.pdtrc(k[i], m[i])


@kernel
def stdtr_each[F: T.fp](df: Vector[F], t: Vector[F], out: Vector[F]) -> None:
    for i in items(df.shape[0]):
        out[i] = math.stdtr(df[i], t[i])


def _assert_within_ulps(got: np.ndarray, expected: np.ndarray, bound: float, label: str) -> None:
    """Equal or both NaN, or within `bound` float32 ulps of a finite normal expected value; a subnormal or zero expected
    value may read as zero (a flushing target), and a zero result carries the sign of zero the reference gives."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    small = np.isfinite(expected) & (np.abs(expected) < F32_TINY) & (np.abs(got - expected) <= F32_TINY)
    with np.errstate(invalid="ignore", over="ignore"):
        ulps = np.abs(got.astype(np.float64) - expected.astype(np.float64)) / np.spacing(np.abs(expected))
        near = np.isfinite(expected) & (np.abs(expected) >= F32_TINY) & (ulps <= bound)
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | small | near) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _assert_within_relative(got: np.ndarray, expected: np.ndarray, label: str) -> None:
    """Equal or both NaN, or within F64_RELATIVE of a finite expected value, with its sign of zero."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.isfinite(expected) & (np.abs(got - expected) <= F64_RELATIVE * np.abs(expected))
        underflow = np.isfinite(expected) & (np.abs(expected) < F64_TINY) & (np.abs(got - expected) <= F64_TINY)
        close = close | underflow
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | close) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _check(kern, reference, arrays: tuple[np.ndarray, ...], bound: float, name: str) -> None:
    """Run the kernel on every device over the arrays in float32 against the bound, and in float64 against the relative
    gate where the device has it; a device without 64-bit floats must refuse float64 by name."""
    for device in krn.devices():
        out = np.zeros(arrays[0].size, np.float32)
        kern[device](*arrays, out, launch=Items(out.size))
        expected = reference(*(a.astype(np.float64) for a in arrays)).astype(np.float32)
        _assert_within_ulps(out, expected, bound, f"{name} on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                kern[device](
                    *(a.astype(np.float64) for a in arrays), np.zeros(out.size, np.float64), launch=Items(out.size)
                )
            continue
        out64 = np.zeros(out.size, np.float64)
        arrays64 = tuple(a.astype(np.float64) for a in arrays)
        kern[device](*arrays64, out64, launch=Items(out.size))
        _assert_within_relative(out64, reference(*arrays64), f"{name} float64 on {device.target.arch}")


def test_distribution_functions_match_scipy_on_every_device() -> None:
    """Each cumulative distribution and survival function within its measured float32 bound of scipy.special; float64
    against the relative gate where the device has it, and refused by name where it has none."""
    _check(bdtr_each, sp.bdtr, _grid(K, N, P), bound=453, name="bdtr")
    _check(bdtrc_each, sp.bdtrc, _grid(K, N, P), bound=349, name="bdtrc")
    _check(chdtr_each, sp.chdtr, _grid(DFS, X), bound=273, name="chdtr")
    _check(chdtrc_each, sp.chdtrc, _grid(DFS, X), bound=149, name="chdtrc")
    _check(fdtr_each, sp.fdtr, _grid(DFN, DFN, X), bound=188, name="fdtr")
    _check(fdtrc_each, sp.fdtrc, _grid(DFN, DFN, X), bound=177, name="fdtrc")
    _check(gdtr_each, sp.gdtr, _grid(RATE, SHAPE, X), bound=189, name="gdtr")
    _check(gdtrc_each, sp.gdtrc, _grid(RATE, SHAPE, X), bound=192, name="gdtrc")
    _check(nbdtr_each, sp.nbdtr, _grid(NBIN_K, NBIN_N, P), bound=158, name="nbdtr")
    _check(nbdtrc_each, sp.nbdtrc, _grid(NBIN_K, NBIN_N, P), bound=219, name="nbdtrc")
    _check(pdtr_each, sp.pdtr, _grid(KPOIS, MEAN), bound=104, name="pdtr")
    _check(pdtrc_each, sp.pdtrc, _grid(KPOIS, MEAN), bound=288, name="pdtrc")
    _check(stdtr_each, sp.stdtr, _grid(DFS, T_GRID), bound=635, name="stdtr")
