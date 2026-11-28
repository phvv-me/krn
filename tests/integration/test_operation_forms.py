"""The operation forms on every device `krn.devices()` lists, each against NumPy: `tanh`, `atanh` and `copysign`, which
are `@Unary` and `@Binary` operations, and `atan2` for the same shapes. Each takes a float scalar in a loop and a Tile
of a ragged 5 by 250 matrix, and a literal operand takes the type of the other operand. `tanh` also runs in place on a
whole Tensor, the whole-Tensor form that capture lowers; a direct call with a whole Tensor is refused for every
operation. Every converted `@Unary` and `@Binary` operation of `krn.math` runs on both shapes within the bound
`test_math.py` states for it, and an Apple refusal names the operation and skips that device."""

import math
from collections.abc import Callable

import numpy as np
import pytest

import krn
from krn import Kernel
from krn.errors import TargetError
from krn.facts.targets import Apple

from ..kernels import operation_form_callers as callers
from ..kernels import unary_form_callers as unary
from .test_math import _assert_within_ulps, _expected, _flags

VECTOR = 1000
MATRIX = (5, 250)
GENERAL = (-3.0, 3.0)
OPEN_UNIT = (-0.9, 0.9)


def _values(domain: tuple[float, float], shape: int | tuple[int, int], seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(*domain, shape).astype(np.float32)


def _check(got: np.ndarray, want: np.ndarray, label: str) -> None:
    np.testing.assert_allclose(got, want.astype(np.float32), rtol=1e-5, atol=1e-6, err_msg=label)


def _unary(
    scalar: Kernel, tile: Kernel, reference: Callable[[np.ndarray], np.ndarray], domain: tuple[float, float]
) -> None:
    x, m = _values(domain, VECTOR, 1), _values(domain, MATRIX, 2)
    for device in krn.devices():
        out = np.zeros_like(x)
        scalar[device](x, out)
        _check(out, reference(x.astype(np.float64)), f"scalar on {device}")
        out = np.zeros_like(m)
        tile[device](m, out)
        _check(out, reference(m.astype(np.float64)), f"tile on {device}")


def _binary(
    scalar: Kernel,
    tile: Kernel,
    reference: Callable[[np.ndarray, np.ndarray], np.ndarray],
    domain: tuple[float, float],
) -> None:
    x, y = _values(domain, VECTOR, 3), _values(domain, VECTOR, 4)
    m, n = _values(domain, MATRIX, 5), _values(domain, MATRIX, 6)
    for device in krn.devices():
        out = np.zeros_like(x)
        scalar[device](x, y, out)
        _check(out, reference(x.astype(np.float64), y.astype(np.float64)), f"scalar on {device}")
        out = np.zeros_like(m)
        tile[device](m, n, out)
        _check(out, reference(m.astype(np.float64), n.astype(np.float64)), f"tile on {device}")


def test_tanh_matches_numpy_on_a_scalar_a_tile_and_a_whole_tensor_on_every_device() -> None:
    _unary(callers.scalar_tanh, callers.tile_tanh, np.tanh, GENERAL)
    m = _values(GENERAL, MATRIX, 2)
    for device in krn.devices():
        stored = m.copy()
        callers.tensor_tanh[device](stored)
        _check(stored, np.tanh(m.astype(np.float64)), f"tensor in place on {device}")


def test_atanh_matches_numpy_on_a_scalar_and_a_tile_on_every_device() -> None:
    _unary(callers.scalar_atanh, callers.tile_atanh, np.arctanh, OPEN_UNIT)


def test_copysign_matches_numpy_on_a_scalar_and_a_tile_on_every_device() -> None:
    _binary(callers.scalar_copysign, callers.tile_copysign, np.copysign, GENERAL)


def test_atan2_matches_numpy_on_a_scalar_and_a_tile_on_every_device() -> None:
    _binary(callers.scalar_atan2, callers.tile_atan2, np.arctan2, GENERAL)


def test_copysign_with_a_literal_operand_matches_numpy_on_every_device() -> None:
    x = _values(GENERAL, VECTOR, 7)
    m = _values(GENERAL, MATRIX, 8)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.scalar_copysign_literal[device](x, out)
        _check(out, np.copysign(-1.0, x.astype(np.float64)), f"scalar literal first on {device}")
        out = np.zeros_like(m)
        callers.tile_copysign_literal[device](m, out)
        _check(out, np.copysign(m.astype(np.float64), -1.0), f"tile literal second on {device}")


def _erf(v: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(v)


# name: (scalar kernel, Tile kernel, NumPy reference, domain, ulps). The bound is the one test_math.py states for the
# function, or for the functions it does not test, the Apple figure its docstring measures, rounded up to whole ulps;
# gelu, silu and softplus compose operations, so their bound is relative, since gelu's 1 + erf(x) cancels for x < 0;
# exp runs its fastest version, which a GPU states to 2**-11 of the value, so its bound is relative too.
UNARY = {
    "exp": (unary.scalar_exp, unary.tile_exp, np.exp, (-5.0, 5.0), None),
    "exp2": (unary.scalar_exp2, unary.tile_exp2, np.exp2, (-5.0, 5.0), 8),
    "exp10": (unary.scalar_exp10, unary.tile_exp10, lambda v: np.power(10.0, v), (-3.0, 3.0), 8),
    "expm1": (unary.scalar_expm1, unary.tile_expm1, np.expm1, (-3.0, 3.0), 5),
    "log": (unary.scalar_log, unary.tile_log, np.log, (0.001, 1000.0), 3),
    "log2": (unary.scalar_log2, unary.tile_log2, np.log2, (0.001, 1000.0), 3),
    "log10": (unary.scalar_log10, unary.tile_log10, np.log10, (0.001, 1000.0), 2),
    "log1p": (unary.scalar_log1p, unary.tile_log1p, np.log1p, (-0.9, 3.0), 4),
    "sqrt": (unary.scalar_sqrt, unary.tile_sqrt, np.sqrt, (0.0, 1000.0), 1),
    "recip": (unary.scalar_recip, unary.tile_recip, lambda v: 1.0 / v, (0.01, 100.0), 1),
    "rsqrt": (unary.scalar_rsqrt, unary.tile_rsqrt, lambda v: 1.0 / np.sqrt(v), (0.01, 100.0), 2),
    "cbrt": (unary.scalar_cbrt, unary.tile_cbrt, np.cbrt, (-1000.0, 1000.0), 1),
    "erf": (unary.scalar_erf, unary.tile_erf, _erf, (-3.0, 3.0), 2),
    "sin": (unary.scalar_sin, unary.tile_sin, np.sin, (-3.0, 3.0), 6),
    "cos": (unary.scalar_cos, unary.tile_cos, np.cos, (-3.0, 3.0), 8),
    "asin": (unary.scalar_asin, unary.tile_asin, np.arcsin, (-1.0, 1.0), 4),
    "acos": (unary.scalar_acos, unary.tile_acos, np.arccos, (-1.0, 1.0), 4),
    "atan": (unary.scalar_atan, unary.tile_atan, np.arctan, (-100.0, 100.0), 5),
    "sinpi": (unary.scalar_sinpi, unary.tile_sinpi, lambda v: np.sin(np.pi * v), (-3.0, 3.0), 4),
    "cospi": (unary.scalar_cospi, unary.tile_cospi, lambda v: np.cos(np.pi * v), (-3.0, 3.0), 4),
    "tanpi": (unary.scalar_tanpi, unary.tile_tanpi, lambda v: np.tan(np.pi * v), (-0.4, 0.4), 6),
    "tanh": (unary.scalar_tanh, unary.tile_tanh, np.tanh, (-3.0, 3.0), 3),
    "sinh": (unary.scalar_sinh, unary.tile_sinh, np.sinh, (-5.0, 5.0), 4),
    "cosh": (unary.scalar_cosh, unary.tile_cosh, np.cosh, (-5.0, 5.0), 4),
    "asinh": (unary.scalar_asinh, unary.tile_asinh, np.arcsinh, (-100.0, 100.0), 4),
    "acosh": (unary.scalar_acosh, unary.tile_acosh, np.arccosh, (1.0, 100.0), 4),
    "atanh": (unary.scalar_atanh, unary.tile_atanh, np.arctanh, (-0.9, 0.9), 5),
    "floor": (unary.scalar_floor, unary.tile_floor, np.floor, (-100.0, 100.0), 0),
    "ceil": (unary.scalar_ceil, unary.tile_ceil, np.ceil, (-100.0, 100.0), 0),
    "trunc": (unary.scalar_trunc, unary.tile_trunc, np.trunc, (-100.0, 100.0), 0),
    "round_away": (
        unary.scalar_round_away,
        unary.tile_round_away,
        lambda v: np.copysign(np.floor(np.abs(v) + 0.5), v),
        (-100.0, 100.0),
        0,
    ),
    "relu": (unary.scalar_relu, unary.tile_relu, lambda v: np.where(v < 0, 0.0, v), (-3.0, 3.0), 0),
    "gelu": (unary.scalar_gelu, unary.tile_gelu, lambda v: v / 2 * (1 + _erf(v / np.sqrt(2))), (-3.0, 3.0), None),
    "silu": (unary.scalar_silu, unary.tile_silu, lambda v: v / (1 + np.exp(-v)), (-3.0, 3.0), None),
    "softplus": (unary.scalar_softplus, unary.tile_softplus, lambda v: np.logaddexp(0.0, v), (-3.0, 3.0), None),
}

# name: (scalar kernel, Tile kernel, NumPy reference, ulps). Both are exact in IEEE, as test_math.py states.
BINARY = {
    "fmod": (unary.scalar_fmod, unary.tile_fmod, np.fmod, 0),
    "nextafter": (
        unary.scalar_nextafter,
        unary.tile_nextafter,
        lambda x, y: np.nextafter(x.astype(np.float32), y.astype(np.float32)),
        0,
    ),
}


def _close(got: np.ndarray, expected: np.ndarray, ulps: int | None, label: str) -> None:
    if ulps is None:
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6, err_msg=label)
    else:
        _assert_within_ulps(got, expected, ulps, label)


ROUND_AWAY_ZERO_SIGN = (
    "open finding: Apple's libm round returns +0 for -0.0 and for a negative input in (-0.5, 0], where IEEE round "
    "keeps the sign, so the device differs from NumPy on those zeros"
)
UNARY_CASES = [
    pytest.param(name, marks=pytest.mark.xfail(strict=False, reason=ROUND_AWAY_ZERO_SIGN))
    if name == "round_away"
    else name
    for name in UNARY
]


@pytest.mark.parametrize("name", UNARY_CASES)
def test_unary_form_matches_numpy_on_a_scalar_and_a_tile_on_every_device(name: str) -> None:
    scalar, tile, reference, domain, ulps = UNARY[name]
    x, m = _values(domain, VECTOR, 1), _values(domain, MATRIX, 2)
    for device in krn.devices():
        for kernel_, data in ((scalar, x), (tile, m)):
            out = np.zeros_like(data)
            try:
                kernel_[device](data, out)
            except TargetError as refused:
                assert isinstance(device.target, Apple) and name in str(refused), str(refused)
                break
            _close(out, _expected(reference, (data,), _flags(device, name)), ulps, f"{name} on {device.target.arch}")


@pytest.mark.parametrize("name", BINARY)
def test_binary_form_matches_numpy_on_a_scalar_and_a_tile_on_every_device(name: str) -> None:
    scalar, tile, reference, ulps = BINARY[name]
    x, y = _values(GENERAL, VECTOR, 3), _values(GENERAL, VECTOR, 4)
    m, n = _values(GENERAL, MATRIX, 5), _values(GENERAL, MATRIX, 6)
    for device in krn.devices():
        for kernel_, a, b in ((scalar, x, y), (tile, m, n)):
            out = np.zeros_like(a)
            try:
                kernel_[device](a, b, out)
            except TargetError as refused:
                assert isinstance(device.target, Apple) and name in str(refused), str(refused)
                break
            _close(out, _expected(reference, (a, b), _flags(device, name)), ulps, f"{name} on {device.target.arch}")
