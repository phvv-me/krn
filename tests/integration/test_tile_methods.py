"""Tile and tensor methods that delegate to `krn.math`, on every device `krn.devices()` lists, each against NumPy: the
method on a tile of a ragged 5 by 250 matrix, its in-place form on the whole tensor, `**` on a scalar and a chain. A
scalar has none of these methods, so its refusal is checked by name."""

import math

import numpy as np
import pytest

import krn
from krn import Blocks, Matrix, block, kernel
from krn import types as T
from krn.errors import CaptureError, TargetError

from ..kernels import reduction_callers as reductions
from ..kernels import tile_method_callers as callers

GENERAL = (-3.0, 3.0)
POSITIVE = (0.5, 4.0)
LOG1P = (-0.9, 3.0)
INTEGERS = (-2.0, 2.0, "integer")
WITH_NAN = (-3.0, 3.0, "nan")
TILE = {
    "exp": callers.tile_exp,
    "exp2": callers.tile_exp2,
    "exp10": callers.tile_exp10,
    "expm1": callers.tile_expm1,
    "log": callers.tile_log,
    "log2": callers.tile_log2,
    "log10": callers.tile_log10,
    "log1p": callers.tile_log1p,
    "sqrt": callers.tile_sqrt,
    "rsqrt": callers.tile_rsqrt,
    "recip": callers.tile_recip,
    "cbrt": callers.tile_cbrt,
    "erf": callers.tile_erf,
    "sin": callers.tile_sin,
    "cos": callers.tile_cos,
    "tanh": callers.tile_tanh,
    "floor": callers.tile_floor,
    "ceil": callers.tile_ceil,
    "trunc": callers.tile_trunc,
}
TENSOR = {
    "exp": callers.tensor_exp,
    "exp2": callers.tensor_exp2,
    "exp10": callers.tensor_exp10,
    "expm1": callers.tensor_expm1,
    "log": callers.tensor_log,
    "log2": callers.tensor_log2,
    "log10": callers.tensor_log10,
    "log1p": callers.tensor_log1p,
    "sqrt": callers.tensor_sqrt,
    "rsqrt": callers.tensor_rsqrt,
    "recip": callers.tensor_recip,
    "cbrt": callers.tensor_cbrt,
    "erf": callers.tensor_erf,
    "sin": callers.tensor_sin,
    "cos": callers.tensor_cos,
    "tanh": callers.tensor_tanh,
    "floor": callers.tensor_floor,
    "ceil": callers.tensor_ceil,
    "trunc": callers.tensor_trunc,
}
REFERENCE = {
    "exp": (np.exp, GENERAL),
    "exp2": (np.exp2, GENERAL),
    "exp10": (lambda v: np.power(10.0, v), GENERAL),
    "expm1": (np.expm1, GENERAL),
    "log": (np.log, POSITIVE),
    "log2": (np.log2, POSITIVE),
    "log10": (np.log10, POSITIVE),
    "log1p": (np.log1p, LOG1P),
    "sqrt": (np.sqrt, POSITIVE),
    "rsqrt": (lambda v: 1.0 / np.sqrt(v), POSITIVE),
    "recip": (lambda v: 1.0 / v, POSITIVE),
    "cbrt": (np.cbrt, GENERAL),
    "erf": (np.vectorize(math.erf, otypes=[np.float64]), GENERAL),
    "sin": (np.sin, GENERAL),
    "cos": (np.cos, GENERAL),
    "tanh": (np.tanh, GENERAL),
    "floor": (np.floor, GENERAL),
    "ceil": (np.ceil, GENERAL),
    "trunc": (np.trunc, GENERAL),
}


def _matrix(domain: tuple[float, float] | tuple[float, float, str]) -> np.ndarray:
    """Uniform values over the domain; a third entry "integer" rounds them, so a threshold of zero is hit, and "nan"
    puts a NaN in every seventh element, so replace_nan has something to replace."""
    values = np.random.default_rng(7).uniform(domain[0], domain[1], (5, 250)).astype(np.float32)
    if "integer" in domain[2:]:
        values = np.round(values)
    if "nan" in domain[2:]:
        values[::7] = np.nan
    return values.astype(np.float32)


def _check(got: np.ndarray, want: np.ndarray, label: str) -> None:
    np.testing.assert_allclose(got, want.astype(np.float32), rtol=1e-5, atol=1e-6, err_msg=label)


def test_each_method_on_a_tile_matches_numpy_on_every_device() -> None:
    for name, (reference, domain) in REFERENCE.items():
        x = _matrix(domain)
        for device in krn.devices():
            out = np.zeros_like(x)
            TILE[name][device](x, out)
            _check(out, reference(x.astype(np.float64)), f"tile {name} on {device}")


def test_each_method_in_place_on_a_whole_tensor_matches_numpy_on_every_device() -> None:
    for name, (reference, domain) in REFERENCE.items():
        x = _matrix(domain)
        for device in krn.devices():
            stored = x.copy()
            TENSOR[name][device](stored)
            _check(stored, reference(x.astype(np.float64)), f"tensor {name}_ on {device}")


def test_pow_and_the_power_operator_match_numpy_on_every_device() -> None:
    x = _matrix(POSITIVE)
    want = x.astype(np.float64) ** 2.5
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.tile_pow[device](x, out)
        _check(out, want, f"tile pow on {device}")
        callers.tile_power_operator[device](x, out)
        _check(out, want, f"tile ** on {device}")
        callers.scalar_power_operator[device](x, out)
        _check(out, want, f"scalar ** on {device}")
        stored = x.copy()
        callers.tensor_pow[device](stored)
        _check(stored, want, f"tensor pow_ on {device}")


def test_fma_on_a_tile_and_in_place_matches_numpy_on_every_device() -> None:
    x = _matrix(GENERAL)
    want = x.astype(np.float64) * 2.0 + 0.5
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.tile_fma[device](x, out)
        _check(out, want, f"tile fma on {device}")
        stored = x.copy()
        callers.tensor_fma[device](stored)
        _check(stored, want, f"tensor fma_ on {device}")


def test_a_chain_of_methods_matches_numpy_on_every_device() -> None:
    x = _matrix(GENERAL)
    want = np.log(np.sqrt(np.exp(x.astype(np.float64))))
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.tile_chain[device](x, out)
        _check(out, want, f"chain on {device}")


def test_tile_and_or_with_a_softmax_operand_match_numpy_on_every_device() -> None:
    x = np.random.default_rng(5).uniform(-2.0, 2.0, (5, 256)).astype(np.float32)
    blocks = x.astype(np.float64).reshape(5, 32, 8)
    weights = np.exp(blocks - blocks.max(axis=-1, keepdims=True))
    soft = (weights / weights.sum(axis=-1, keepdims=True)).reshape(x.shape)
    want = {"and": (x > -1.0) & (soft > 0.05), "or": (x < -1.0) | (soft > 0.05)}
    for device in krn.devices():
        for name, caller in (("and", callers.tile_and_softmax), ("or", callers.tile_or_softmax)):
            out = np.zeros(x.shape, np.bool_)
            caller[device](x, out)
            np.testing.assert_array_equal(out, want[name], err_msg=f"tile {name} on {device}")


def test_a_scalar_method_is_refused_by_name_with_its_function_form_on_every_device() -> None:
    x = _matrix(GENERAL)
    refusal = r"`exp` is not a method of f32: call the function form, `math\.exp\(x\)`"
    for device in krn.devices():
        with pytest.raises(CaptureError, match=refusal):
            callers.scalar_exp_method[device](x, np.zeros_like(x))


# The in-place tile form of each unary method in REFERENCE: a step on the tile, stored back into the matrix.
@kernel
def tile_inplace_exp(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.exp_()
    x[rows, cols] = tile


@kernel
def tile_inplace_exp2(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.exp2_()
    x[rows, cols] = tile


@kernel
def tile_inplace_exp10(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.exp10_()
    x[rows, cols] = tile


@kernel
def tile_inplace_expm1(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.expm1_()
    x[rows, cols] = tile


@kernel
def tile_inplace_log(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.log_()
    x[rows, cols] = tile


@kernel
def tile_inplace_log2(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.log2_()
    x[rows, cols] = tile


@kernel
def tile_inplace_log10(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.log10_()
    x[rows, cols] = tile


@kernel
def tile_inplace_log1p(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.log1p_()
    x[rows, cols] = tile


@kernel
def tile_inplace_sqrt(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.sqrt_()
    x[rows, cols] = tile


@kernel
def tile_inplace_rsqrt(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.rsqrt_()
    x[rows, cols] = tile


@kernel
def tile_inplace_recip(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.recip_()
    x[rows, cols] = tile


@kernel
def tile_inplace_cbrt(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.cbrt_()
    x[rows, cols] = tile


@kernel
def tile_inplace_erf(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.erf_()
    x[rows, cols] = tile


@kernel
def tile_inplace_sin(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.sin_()
    x[rows, cols] = tile


@kernel
def tile_inplace_cos(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.cos_()
    x[rows, cols] = tile


@kernel
def tile_inplace_tanh(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.tanh_()
    x[rows, cols] = tile


@kernel
def tile_inplace_floor(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.floor_()
    x[rows, cols] = tile


@kernel
def tile_inplace_ceil(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.ceil_()
    x[rows, cols] = tile


@kernel
def tile_inplace_trunc(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.trunc_()
    x[rows, cols] = tile


TILE_INPLACE = {
    "exp": tile_inplace_exp,
    "exp2": tile_inplace_exp2,
    "exp10": tile_inplace_exp10,
    "expm1": tile_inplace_expm1,
    "log": tile_inplace_log,
    "log2": tile_inplace_log2,
    "log10": tile_inplace_log10,
    "log1p": tile_inplace_log1p,
    "sqrt": tile_inplace_sqrt,
    "rsqrt": tile_inplace_rsqrt,
    "recip": tile_inplace_recip,
    "cbrt": tile_inplace_cbrt,
    "erf": tile_inplace_erf,
    "sin": tile_inplace_sin,
    "cos": tile_inplace_cos,
    "tanh": tile_inplace_tanh,
    "floor": tile_inplace_floor,
    "ceil": tile_inplace_ceil,
    "trunc": tile_inplace_trunc,
}


def test_each_in_place_tile_method_matches_numpy_on_every_device() -> None:
    for name, (reference, domain) in REFERENCE.items():
        x = _matrix(domain)
        for device in krn.devices():
            stored = x.copy()
            TILE_INPLACE[name][device](stored)
            _check(stored, reference(x.astype(np.float64)), f"tile {name}_ on {device}")


# Group 1, activations and rounding: the tile form and the in-place tile form of each, against NumPy float64. The
# definitions follow tile.py: gelu is the exact x * Phi(x), round ties to even and round_away ties away from zero.
_ERF = np.vectorize(math.erf, otypes=[np.float64])
REFERENCE_MORE = {
    "abs": (np.abs, GENERAL),
    "relu": (lambda v: np.maximum(v, 0.0), GENERAL),
    "sigmoid": (lambda v: 1.0 / (1.0 + np.exp(-v)), GENERAL),
    "silu": (lambda v: v / (1.0 + np.exp(-v)), GENERAL),
    "softplus": (lambda v: np.logaddexp(0.0, v), GENERAL),
    "gelu": (lambda v: 0.5 * v * (1.0 + _ERF(v / np.sqrt(2.0))), GENERAL),
    "round": (np.round, GENERAL),
    "round_away": (lambda v: np.sign(v) * np.floor(np.abs(v) + 0.5), GENERAL),
    # Group 2, binary ops with a scalar operand (the tile form takes a float as `other`, pow a float exponent).
    "add": (lambda v: v + 1.5, GENERAL),
    "sub": (lambda v: v - 1.5, GENERAL),
    "mul": (lambda v: v * 1.5, GENERAL),
    "div": (lambda v: v / 1.5, GENERAL),
    "pow": (lambda v: np.power(v, 2.5), POSITIVE),
    "fma": (lambda v: v * 2.0 + 0.5, GENERAL),
    # Group 3, replace_* against a zero threshold on integer-valued data, and replace_nan on data with NaNs. The
    # replaced value is 9.0 wherever the comparison holds; a NaN is replaced where the NaN predicate holds.
    "replace_eq": (lambda v: np.where(v == 0.0, 9.0, v), INTEGERS),
    "replace_ne": (lambda v: np.where(v != 0.0, 9.0, v), INTEGERS),
    "replace_lt": (lambda v: np.where(v < 0.0, 9.0, v), INTEGERS),
    "replace_le": (lambda v: np.where(v <= 0.0, 9.0, v), INTEGERS),
    "replace_gt": (lambda v: np.where(v > 0.0, 9.0, v), INTEGERS),
    "replace_ge": (lambda v: np.where(v >= 0.0, 9.0, v), INTEGERS),
    "replace_nan": (lambda v: np.where(np.isnan(v), 9.0, v), WITH_NAN),
    "clip": (lambda v: np.clip(v, -1.0, 1.0), GENERAL),
}


@kernel
def tile_abs(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].abs()


@kernel
def tile_relu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].relu()


@kernel
def tile_sigmoid(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].sigmoid()


@kernel
def tile_silu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].silu()


@kernel
def tile_softplus(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].softplus()


@kernel
def tile_gelu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].gelu()


@kernel
def tile_round(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].round()


@kernel
def tile_round_away(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].round_away()


@kernel
def tile_inplace_abs_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.abs_()
    x[rows, cols] = tile


@kernel
def tile_inplace_relu_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.relu_()
    x[rows, cols] = tile


@kernel
def tile_inplace_sigmoid_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.sigmoid_()
    x[rows, cols] = tile


@kernel
def tile_inplace_silu_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.silu_()
    x[rows, cols] = tile


@kernel
def tile_inplace_softplus_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.softplus_()
    x[rows, cols] = tile


@kernel
def tile_inplace_gelu_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.gelu_()
    x[rows, cols] = tile


@kernel
def tile_inplace_round_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.round_()
    x[rows, cols] = tile


@kernel
def tile_inplace_round_away_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.round_away_()
    x[rows, cols] = tile


TILE_MORE = {
    "abs": tile_abs,
    "relu": tile_relu,
    "sigmoid": tile_sigmoid,
    "silu": tile_silu,
    "softplus": tile_softplus,
    "gelu": tile_gelu,
    "round": tile_round,
    "round_away": tile_round_away,
}
TILE_INPLACE.update(
    {
        "abs": tile_inplace_abs_step,
        "relu": tile_inplace_relu_step,
        "sigmoid": tile_inplace_sigmoid_step,
        "silu": tile_inplace_silu_step,
        "softplus": tile_inplace_softplus_step,
        "gelu": tile_inplace_gelu_step,
        "round": tile_inplace_round_step,
        "round_away": tile_inplace_round_away_step,
    }
)


def test_each_later_group_tile_method_matches_numpy_on_every_device() -> None:
    for name, (reference, domain) in REFERENCE_MORE.items():
        x = _matrix(domain)
        for device in krn.devices():
            out = np.zeros_like(x)
            TILE_MORE[name][device](x, out)
            _check(out, reference(x.astype(np.float64)), f"tile {name} on {device}")


def test_each_later_group_in_place_tile_method_matches_numpy_on_every_device() -> None:
    for name, (reference, domain) in REFERENCE_MORE.items():
        x = _matrix(domain)
        for device in krn.devices():
            stored = x.copy()
            TILE_INPLACE[name][device](stored)
            _check(stored, reference(x.astype(np.float64)), f"tile {name}_ on {device}")


# Group 2, binary ops with scalar operands: the tile form and the in-place tile form, against NumPy float64.
@kernel
def tile_add(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].add(1.5)


@kernel
def tile_sub(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].sub(1.5)


@kernel
def tile_mul(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].mul(1.5)


@kernel
def tile_div(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].div(1.5)


@kernel
def tile_pow(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].pow(2.5)


@kernel
def tile_fma(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].fma(2.0, 0.5)


@kernel
def tile_inplace_add_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.add_(1.5)
    x[rows, cols] = tile


@kernel
def tile_inplace_sub_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.sub_(1.5)
    x[rows, cols] = tile


@kernel
def tile_inplace_mul_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.mul_(1.5)
    x[rows, cols] = tile


@kernel
def tile_inplace_div_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.div_(1.5)
    x[rows, cols] = tile


@kernel
def tile_inplace_pow_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.pow_(2.5)
    x[rows, cols] = tile


@kernel
def tile_inplace_fma_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.fma_(2.0, 0.5)
    x[rows, cols] = tile


TILE_MORE.update({"add": tile_add, "sub": tile_sub, "mul": tile_mul, "div": tile_div, "pow": tile_pow, "fma": tile_fma})
TILE_INPLACE.update(
    {
        "add": tile_inplace_add_step,
        "sub": tile_inplace_sub_step,
        "mul": tile_inplace_mul_step,
        "div": tile_inplace_div_step,
        "pow": tile_inplace_pow_step,
        "fma": tile_inplace_fma_step,
    }
)


# Group 3, replace_* and clip: the tile form and the in-place tile form, against NumPy float64.
@kernel
def tile_replace_eq(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].replace_eq(0.0, 9.0)


@kernel
def tile_replace_ne(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].replace_ne(0.0, 9.0)


@kernel
def tile_replace_lt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].replace_lt(0.0, 9.0)


@kernel
def tile_replace_le(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].replace_le(0.0, 9.0)


@kernel
def tile_replace_gt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].replace_gt(0.0, 9.0)


@kernel
def tile_replace_ge(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].replace_ge(0.0, 9.0)


@kernel
def tile_replace_nan(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].replace_nan(9.0)


@kernel
def tile_clip(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    out[rows, cols] = x[rows, cols].clip(-1.0, 1.0)


@kernel
def tile_inplace_replace_eq_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.replace_eq_(0.0, 9.0)
    x[rows, cols] = tile


@kernel
def tile_inplace_replace_ne_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.replace_ne_(0.0, 9.0)
    x[rows, cols] = tile


@kernel
def tile_inplace_replace_lt_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.replace_lt_(0.0, 9.0)
    x[rows, cols] = tile


@kernel
def tile_inplace_replace_le_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.replace_le_(0.0, 9.0)
    x[rows, cols] = tile


@kernel
def tile_inplace_replace_gt_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.replace_gt_(0.0, 9.0)
    x[rows, cols] = tile


@kernel
def tile_inplace_replace_ge_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.replace_ge_(0.0, 9.0)
    x[rows, cols] = tile


@kernel
def tile_inplace_replace_nan_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.replace_nan_(9.0)
    x[rows, cols] = tile


@kernel
def tile_inplace_clip_step(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 250)
    tile = x[rows, cols]
    tile.clip_(-1.0, 1.0)
    x[rows, cols] = tile


TILE_MORE.update(
    {
        "replace_eq": tile_replace_eq,
        "replace_ne": tile_replace_ne,
        "replace_lt": tile_replace_lt,
        "replace_le": tile_replace_le,
        "replace_gt": tile_replace_gt,
        "replace_ge": tile_replace_ge,
        "replace_nan": tile_replace_nan,
        "clip": tile_clip,
    }
)
TILE_INPLACE.update(
    {
        "replace_eq": tile_inplace_replace_eq_step,
        "replace_ne": tile_inplace_replace_ne_step,
        "replace_lt": tile_inplace_replace_lt_step,
        "replace_le": tile_inplace_replace_le_step,
        "replace_gt": tile_inplace_replace_gt_step,
        "replace_ge": tile_inplace_replace_ge_step,
        "replace_nan": tile_inplace_replace_nan_step,
        "clip": tile_inplace_clip_step,
    }
)


# Group 4, reductions over the row axis of a ragged 5 by 250 matrix. The row reductions and argmax and argmin are the
# house callers in tests/kernels/reduction_callers.py, run here on every device against NumPy; cumsum is written here.
GROUP4_ROWS = {
    "sum": (reductions.row_sum, lambda x: x.sum(axis=1, keepdims=True), GENERAL),
    "prod": (reductions.row_prod, lambda x: x.prod(axis=1, keepdims=True), (0.99, 1.01)),
    "mean": (reductions.row_mean, lambda x: x.mean(axis=1, keepdims=True), GENERAL),
    "norm": (reductions.row_norm, lambda x: np.sqrt((x * x).sum(axis=1, keepdims=True)), GENERAL),
    "logsumexp": (reductions.row_logsumexp, lambda x: np.log(np.exp(x).sum(axis=1, keepdims=True)), (-3.0, 3.0)),
    "max": (reductions.row_max, lambda x: x.max(axis=1, keepdims=True), (-3.0, 3.0)),
    "min": (reductions.row_min, lambda x: x.min(axis=1, keepdims=True), (-3.0, 3.0)),
}
GROUP4_ARG = {"argmax": (reductions.row_argmax, np.argmax), "argmin": (reductions.row_argmin, np.argmin)}


def _wide(domain: tuple[float, float]) -> np.ndarray:
    """A 5 by 256 matrix: cumsum needs a row that is a whole number of 32-lane registers, and 250 is not."""
    return np.random.default_rng(7).uniform(*domain, (5, 256)).astype(np.float32)


@kernel
def tile_cumsum(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].cumsum(axis=1)


GROUP4_CUMSUM = (tile_cumsum, lambda v: np.cumsum(v, axis=1), GENERAL)


def test_each_group4_row_reduction_matches_numpy_on_every_device() -> None:
    for name, (kernel_of, reference, domain) in GROUP4_ROWS.items():
        x = _matrix(domain)
        want = reference(x.astype(np.float64))
        for device in krn.devices():
            out = np.zeros((5, 1), np.float32)
            kernel_of[device](x, out)
            np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-5, err_msg=f"{name} on {device}")


def test_argmax_and_argmin_of_each_row_match_numpy_on_every_device() -> None:
    x = _matrix(GENERAL)
    for name, (kernel_of, reference) in GROUP4_ARG.items():
        for device in krn.devices():
            out = np.zeros((5, 1), np.int32)
            kernel_of[device](x, out)
            np.testing.assert_array_equal(out.ravel(), reference(x, axis=1), err_msg=f"{name} on {device}")


# Group 5, the softmax family on the 5 by 256 matrix, one warp per row: the axis forms along each row, and the in-place
# block forms over blocks of one row by eight columns, as the house test writes them (x[rows, cols].softmax_[1, 8]()).
@kernel
def tile_softmax(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].softmax(axis=1)


@kernel
def tile_log_softmax(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].log_softmax(axis=1)


@kernel
def tile_inplace_softmax_blocks(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    x[rows, cols].softmax_[1, 8]()


@kernel
def tile_inplace_log_softmax_blocks(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    x[rows, cols].log_softmax_[1, 8]()


def _softmax_rows(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _log_softmax_rows(v: np.ndarray) -> np.ndarray:
    s = v - v.max(axis=1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


def _softmax_blocks(v: np.ndarray) -> np.ndarray:
    b = v.reshape(v.shape[0], -1, 8)
    e = np.exp(b - b.max(axis=2, keepdims=True))
    return (e / e.sum(axis=2, keepdims=True)).reshape(v.shape)


def _log_softmax_blocks(v: np.ndarray) -> np.ndarray:
    b = v.reshape(v.shape[0], -1, 8)
    s = b - b.max(axis=2, keepdims=True)
    return (s - np.log(np.exp(s).sum(axis=2, keepdims=True))).reshape(v.shape)


def test_group5_softmax_family_matches_numpy_on_every_device() -> None:
    x = _wide(GENERAL)
    launch = Blocks(1, 5, threads=32)
    for device in krn.devices():
        out = np.zeros_like(x)
        tile_softmax[device](x, out, launch=launch)
        _check(out, _softmax_rows(x.astype(np.float64)), f"softmax on {device}")
        out = np.zeros_like(x)
        tile_log_softmax[device](x, out, launch=launch)
        _check(out, _log_softmax_rows(x.astype(np.float64)), f"log_softmax on {device}")
        stored = x.copy()
        tile_inplace_softmax_blocks[device](stored, launch=launch)
        _check(stored, _softmax_blocks(x.astype(np.float64)), f"softmax_ blocks on {device}")
        stored = x.copy()
        tile_inplace_log_softmax_blocks[device](stored, launch=launch)
        _check(stored, _log_softmax_blocks(x.astype(np.float64)), f"log_softmax_ blocks on {device}")


# Group 6, structural ops. Each runner takes a device, runs the method, asserts the result against NumPy (or the named
# refusal) and returns "executed" or "refused"; the table classifies each cell from that return value.
_WIDE_LAUNCH = Blocks(1, 5, threads=32)
_SQUARE_LAUNCH = Blocks(1, 1, threads=32)


@kernel
def g6_to(x: Matrix[T.f32], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].to(T.f16)


@kernel
def g6_to_(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    tile = x[rows, cols]
    tile.to_(T.f32)
    x[rows, cols] = tile


@kernel
def g6_view(x: Matrix[T.f32], out: Matrix[T.u32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].view(T.u32)


@kernel
def g6_transpose(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = x[rows, cols].transpose()


@kernel
def g6_fragment(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].from_fragment(x[rows, cols].fragment())


@kernel
def g6_map(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].map(lambda t: t * 2.0)


@kernel
def g6_map_(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    tile = x[rows, cols]
    tile.map_(lambda t: t * 2.0)
    x[rows, cols] = tile


@kernel
def g6_where(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].where(x[rows, cols] > 0.0, 9.0)


@kernel
def g6_where_(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    tile = x[rows, cols]
    tile.where_(tile > 0.0, 9.0)
    x[rows, cols] = tile


@kernel
def g6_dot(x: Matrix[T.f32], w: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = x[rows, cols].dot(w[rows, cols], D=T.f32, Acc=T.f32)


@kernel
def g6_mma(x: Matrix[T.f32], w: Matrix[T.f32], acc: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = x[rows, cols].mma(w[rows, cols], acc[rows, cols])


@kernel
def g6_pad(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[0:10, 0:10] = x[rows, cols].pad[1, 1](0.0)


@kernel
def g6_relayout(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 256)
    out[rows, cols] = x[rows, cols].relayout("cyclic")


@kernel
def g6_ein(x: Matrix[T.f32], w: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = x[rows, cols].ein("i j, j k -> i k", w[rows, cols])


@kernel
def g6_conv(x: Matrix[T.f32], w: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[0:7, 0:7] = x[rows, cols].conv[2, 2](w[0:2, 0:2])


@kernel
def g6_conv_wide_weight(x: Matrix[T.f32], w: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = x[rows, cols].conv[2, 2](w[rows, cols])


def _wide_values() -> np.ndarray:
    return np.random.default_rng(7).uniform(-1, 1, (5, 256)).astype(np.float32)


def _square(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, (8, 8)).astype(np.float32)


def _run_wide_out(kernel_of, device, out_dtype) -> np.ndarray:
    x = _wide_values()
    out = np.zeros(x.shape, out_dtype)
    kernel_of[device](x, out, launch=_WIDE_LAUNCH)
    return out


def _run_square_out(kernel_of, device, *operands) -> np.ndarray:
    out = np.zeros((8, 8), np.float32)
    kernel_of[device](*operands, out, launch=_SQUARE_LAUNCH)
    return out


def _g6_to(device) -> str:
    x = _wide_values()
    out = np.zeros(x.shape, np.float16)
    g6_to[device](x, out, launch=_WIDE_LAUNCH)
    np.testing.assert_array_equal(out, x.astype(np.float16), err_msg=f"to f16 on {device}")
    return "executed"


def _g6_to_in_place(device) -> str:
    x = _wide_values()
    stored = x.copy()
    g6_to_[device](stored, launch=_WIDE_LAUNCH)
    np.testing.assert_array_equal(stored, x, err_msg=f"to_ f32 on {device}")
    return "executed"


def _g6_view(device) -> str:
    x = _wide_values()
    out = np.zeros(x.shape, np.uint32)
    g6_view[device](x, out, launch=_WIDE_LAUNCH)
    np.testing.assert_array_equal(out, x.view(np.uint32), err_msg=f"view u32 on {device}")
    return "executed"


def _g6_transpose(device) -> str:
    x = _square(3)
    np.testing.assert_allclose(_run_square_out(g6_transpose, device, x), x.T, err_msg=f"transpose on {device}")
    return "executed"


def _g6_fragment(device) -> str:
    x = _wide_values()
    try:
        out = _run_wide_out(g6_fragment, device, np.float32)
    except TargetError as error:  # a one-lane warp holds no 32-lane fragment: refused by name, never silent
        assert "layout" in str(error) and "Instead:" in str(error), (device, str(error))
        return "refused"
    np.testing.assert_array_equal(out, x, err_msg=f"fragment round trip on {device}")
    return "executed"


def _g6_map(device) -> str:
    x = _wide_values()
    out = _run_wide_out(g6_map, device, np.float32)
    np.testing.assert_allclose(out, 2.0 * x, rtol=1e-6, err_msg=f"map on {device}")
    return "executed"


def _g6_map_in_place(device) -> str:
    x = _wide_values()
    stored = x.copy()
    g6_map_[device](stored, launch=_WIDE_LAUNCH)
    np.testing.assert_allclose(stored, 2.0 * x, rtol=1e-6, err_msg=f"map_ on {device}")
    return "executed"


def _g6_where(device) -> str:
    x = _wide_values()
    out = _run_wide_out(g6_where, device, np.float32)
    np.testing.assert_array_equal(out, np.where(x > 0.0, x, np.float32(9.0)), err_msg=f"where on {device}")
    return "executed"


def _g6_where_in_place(device) -> str:
    x = _wide_values()
    stored = x.copy()
    g6_where_[device](stored, launch=_WIDE_LAUNCH)
    np.testing.assert_array_equal(stored, np.where(x > 0.0, x, np.float32(9.0)), err_msg=f"where_ on {device}")
    return "executed"


def _g6_dot(device) -> str:
    x, w = _square(3), _square(4)
    np.testing.assert_allclose(
        _run_square_out(g6_dot, device, x, w),
        x.astype(np.float64) @ w,
        rtol=1e-5,
        atol=1e-6,
        err_msg=f"dot on {device}",
    )
    return "executed"


def _g6_mma(device) -> str:
    x, w, acc = _square(3), _square(4), _square(5)
    np.testing.assert_allclose(
        _run_square_out(g6_mma, device, x, w, acc),
        x.astype(np.float64) @ w + acc,
        rtol=1e-5,
        atol=1e-5,
        err_msg=f"mma on {device}",
    )
    return "executed"


def _g6_pad(device) -> str:
    x = _square(3)
    out = np.zeros((10, 10), np.float32)
    g6_pad[device](x, out, launch=_SQUARE_LAUNCH)
    np.testing.assert_array_equal(out, np.pad(x, 1, constant_values=0.0), err_msg=f"pad[1, 1] on {device}")
    return "executed"


def _g6_relayout(device) -> str:
    x = _wide_values()
    try:
        out = _run_wide_out(g6_relayout, device, np.float32)
    except TargetError as error:
        assert "layout" in str(error) and "Instead:" in str(error), (device, str(error))
        return "refused"
    np.testing.assert_array_equal(out, x, err_msg=f"relayout cyclic on {device}")
    return "executed"


def _g6_ein(device) -> str:
    x, w = _square(3), _square(4)
    np.testing.assert_allclose(
        _run_square_out(g6_ein, device, x, w),
        x.astype(np.float64) @ w,
        rtol=1e-5,
        atol=1e-6,
        err_msg=f"ein on {device}",
    )
    return "executed"


def _g6_conv(device) -> str:
    """The valid-weight form runs: each valid 2 by 2 window of x, unflipped, against the 2 by 2 weight tile. A weight of
    the wrong shape is refused by name before the device runs."""
    x, w = _square(3), _square(4)
    out = np.zeros((7, 7), np.float32)
    g6_conv[device](x, w, out, launch=_SQUARE_LAUNCH)
    windows = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), (2, 2))
    want = np.einsum("ijab,ab->ij", windows, w[0:2, 0:2].astype(np.float64))
    _check(out, want, f"conv valid window on {device}")
    try:
        _run_square_out(g6_conv_wide_weight, device, x, w)
    except CaptureError as error:
        assert "needs a weight of shape (2, 2)" in str(error), (device, str(error))
        return "executed"
    raise AssertionError(f"conv accepted an 8 by 8 weight for a 2 by 2 window on {device}")


GROUP6_RUNS = {
    "to": _g6_to,
    "to_": _g6_to_in_place,
    "view": _g6_view,
    "transpose": _g6_transpose,
    "fragment": _g6_fragment,
    "from_fragment": _g6_fragment,
    "map": _g6_map,
    "map_": _g6_map_in_place,
    "where": _g6_where,
    "where_": _g6_where_in_place,
    "dot": _g6_dot,
    "mma": _g6_mma,
    "pad": _g6_pad,
    "relayout": _g6_relayout,
    "ein": _g6_ein,
    "conv": _g6_conv,
}


def test_group6_structural_methods_execute_or_refuse_by_name_on_every_device() -> None:
    for run in GROUP6_RUNS.values():
        for device in krn.devices():
            run(device)


def test_cumsum_along_each_row_matches_numpy_on_every_device() -> None:
    kernel_of, reference, domain = GROUP4_CUMSUM
    x = _wide(domain)
    want = reference(x.astype(np.float64))
    bound = 1e-6 + 1e-5 * np.cumsum(np.abs(x.astype(np.float64)), axis=1)  # the error of a sum scales with what it sums
    for device in krn.devices():
        out = np.zeros_like(x)
        kernel_of[device](x, out, launch=Blocks(1, 5, threads=32))  # one warp per row, five rows
        error = np.abs(out.astype(np.float64) - want)
        worst = np.unravel_index(np.argmax(error - bound), error.shape)
        assert (error <= bound).all(), f"cumsum on {device}: {error[worst]} at {worst}, bound {bound[worst]}"
