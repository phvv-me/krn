"""The elementwise methods that delegate to `krn.math`, on every device `krn.devices()` lists, each against NumPy: the
method on a tile of a ragged 5 by 250 matrix, its in-place form on the whole tensor, and the edge values (NaN,
infinities, signed zero, the thresholds themselves). Also the integer and half-precision forms, and `where` with a
literal first."""

import math

import numpy as np
import pytest

import krn
from krn.errors import TargetError
from tests.kernels import elementwise_callers as callers

EDGES = (np.nan, np.inf, -np.inf, -0.0, 0.5, -1.0, 1.5, 0.0)


def _matrix() -> np.ndarray:
    """A seeded 5 by 250 float32 matrix in (-3, 3), whose first row starts with the edge values."""
    x = np.random.default_rng(11).uniform(-3.0, 3.0, (5, 250)).astype(np.float32)
    x[0, : len(EDGES)] = EDGES
    return x


def _erf(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def _check(got: np.ndarray, want: np.ndarray, label: str, rtol: float = 1e-5, atol: float = 1e-6) -> None:
    np.testing.assert_allclose(got, want.astype(np.float32), rtol=rtol, atol=atol, err_msg=label)


CASES = {
    "relu": (callers.tile_relu, callers.tensor_relu, lambda x: np.where(x < 0.0, 0.0, x)),
    "gelu": (callers.tile_gelu, callers.tensor_gelu, lambda x: 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))),
    "silu": (callers.tile_silu, callers.tensor_silu, lambda x: x / (1.0 + np.exp(-x))),
    "sigmoid": (callers.tile_sigmoid, callers.tensor_sigmoid, lambda x: 1.0 / (1.0 + np.exp(-x))),
    "softplus": (callers.tile_softplus, callers.tensor_softplus, lambda x: np.logaddexp(0.0, x)),
    "round": (callers.tile_round, callers.tensor_round, np.round),
    "round_away": (
        callers.tile_round_away,
        callers.tensor_round_away,
        lambda x: np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)),
    ),
    "abs": (callers.tile_abs, callers.tensor_abs, np.abs),
    "clip": (callers.tile_clip, callers.tensor_clip, lambda x: np.clip(x, -1.0, 1.5)),
    "where": (callers.tile_where, callers.tensor_where, lambda x: np.where(x > 0.0, x, 2.0)),
    "replace_lt": (callers.tile_replace_lt, callers.tensor_replace_lt, lambda x: np.where(x < 0.5, 7.0, x)),
    "replace_le": (callers.tile_replace_le, callers.tensor_replace_le, lambda x: np.where(x <= 0.5, 7.0, x)),
    "replace_gt": (callers.tile_replace_gt, callers.tensor_replace_gt, lambda x: np.where(x > 0.5, 7.0, x)),
    "replace_ge": (callers.tile_replace_ge, callers.tensor_replace_ge, lambda x: np.where(x >= 0.5, 7.0, x)),
    "replace_eq": (callers.tile_replace_eq, callers.tensor_replace_eq, lambda x: np.where(x == 0.5, 7.0, x)),
    "replace_ne": (callers.tile_replace_ne, callers.tensor_replace_ne, lambda x: np.where(x != 0.5, 7.0, x)),
    "replace_nan": (callers.tile_replace_nan, callers.tensor_replace_nan, lambda x: np.where(np.isnan(x), 7.0, x)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_method_on_a_tile_and_in_place_on_a_tensor_matches_numpy_on_every_device(name: str) -> None:
    tile, tensor, reference = CASES[name]
    x = _matrix()
    with np.errstate(invalid="ignore", over="ignore"):
        want = reference(x.astype(np.float64))
    for device in krn.devices():
        out = np.zeros_like(x)
        tile[device](x, out)
        _check(out, want, f"tile {name} on {device}")
        stored = x.copy()
        tensor[device](stored)
        _check(stored, want, f"tensor {name}_ on {device}")


@pytest.mark.parametrize("name", ["round", "round_away"])
def test_ties_round_as_numpy_on_every_device(name: str) -> None:
    """Ties 0.5, 1.5, 2.5, -0.5 and -2.5: `round` sends each to the even neighbour, `round_away` away from zero."""
    tile, _, reference = CASES[name]
    x = _matrix()
    x[1, :5] = np.array([0.5, 1.5, 2.5, -0.5, -2.5], np.float32)
    want = reference(x.astype(np.float64))
    for device in krn.devices():
        out = np.zeros_like(x)
        tile[device](x, out)
        _check(out, want, f"tile {name} ties on {device}")


def test_where_with_a_callable_condition_matches_numpy_on_every_device() -> None:
    x = _matrix()
    want = np.where(x < -1.0, x, 2.0)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.tile_where_callable[device](x, out)
        _check(out, want, f"tile where(lambda) on {device}")


def test_where_with_a_literal_first_takes_the_type_of_the_array_on_every_device() -> None:
    """The literal 2.0 meets the f32 array, so it adopts f32 and the result is f32: the condition sets no type."""
    x = _matrix()
    want = np.where(x > 0.0, 2.0, x)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.where_literal_first[device](x, out)
        _check(out, want, f"where with a literal first on {device}")


def test_a_where_of_two_python_integers_takes_the_type_of_the_tile_beside_it_on_every_device() -> None:
    """`where(x < 0, -1, 1) * x` on an i32 tile: the 2 integers have no width until the tile gives them one, and the
    conversion to it once printed a widening of 64 bits to 32 that no compiler takes."""
    x = np.random.default_rng(17).integers(-9, 28, (8, 8), dtype=np.int32)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.where_of_two_integers[device](x, out)
        np.testing.assert_array_equal(out, np.abs(x), err_msg=f"where of 2 integers on {device}")


def test_a_checked_arm_of_where_runs_only_on_the_lanes_that_take_it_on_every_device() -> None:
    """`where(d != 0, n // d, 0)` with zeros in d: the division runs where d is not zero, and zeros raise nothing."""
    rng = np.random.default_rng(13)
    n = rng.integers(-50, 50, (5, 250), dtype=np.int32)
    d = rng.integers(-5, 6, (5, 250), dtype=np.int32)
    d[0, :6] = 0
    want = np.where(d != 0, n // np.where(d != 0, d, 1), 0)
    for device in krn.devices():
        out = np.zeros_like(n)
        callers.where_checked_quotient[device](n, d, out)
        np.testing.assert_array_equal(out, want, err_msg=f"where with a checked quotient on {device}")


def test_the_taken_checked_arm_of_where_still_raises_overflow_on_every_device() -> None:
    """Both arms divide, and every lane takes the first, so the second (dividing by zero) must raise nothing. The first
    overflows at one lane, the signed minimum over -1, and that raises OverflowError."""
    n = np.full((5, 250), 7, np.int32)
    d = np.full((5, 250), 2, np.int32)
    e = np.zeros((5, 250), np.int32)
    for device in krn.devices():
        out = np.zeros_like(n)
        callers.where_both_checked_quotients[device](n, d, e, out)
        np.testing.assert_array_equal(out, n // d, err_msg=f"where with two checked arms on {device}")
        n[0, 0], d[0, 0] = np.iinfo(np.int32).min, -1
        with pytest.raises(OverflowError):
            callers.where_both_checked_quotients[device](n, d, e, out)
        n[0, 0], d[0, 0] = 7, 2


HALF = {"relu": (callers.half_relu, lambda x: np.where(x < 0.0, 0.0, x))}
# an activation that needs an exponential has no half form: krn computes no function in float32 for its caller
REFUSED_HALF = {
    "gelu": callers.half_gelu,
    "sigmoid": callers.half_sigmoid,
    "silu": callers.half_silu,
    "softplus": callers.half_softplus,
}


@pytest.mark.parametrize("name", list(HALF))
def test_a_half_precision_method_matches_numpy_on_every_device(name: str) -> None:
    kernel, reference = HALF[name]
    x = np.random.default_rng(3).uniform(-3.0, 3.0, (5, 250)).astype(np.float16)
    want = reference(x.astype(np.float64))
    for device in krn.devices():
        out = np.zeros_like(x)
        kernel[device](x, out)
        _check(out.astype(np.float32), want, f"half {name} on {device}", rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("name", list(REFUSED_HALF))
def test_a_half_precision_activation_is_refused_with_the_conversion_to_write_on_every_device(name: str) -> None:
    x = np.zeros((5, 250), np.float16)
    for device in krn.devices():
        with pytest.raises(TargetError, match=f"{name} has no f16 form") as refusal:
            REFUSED_HALF[name][device](x, np.zeros_like(x))
        assert ".to(T.f32)" in str(refusal.value), (device.target.arch, str(refusal.value))


INTEGER = {
    "abs": (callers.int_abs, np.abs),
    "clip": (callers.int_clip, lambda x: np.clip(x, -3, 4)),
    "replace_lt": (callers.int_replace_lt, lambda x: np.where(x < 0, 7, x)),
}


@pytest.mark.parametrize("name", list(INTEGER))
def test_an_integer_method_matches_numpy_on_every_device(name: str) -> None:
    kernel, reference = INTEGER[name]
    x = np.random.default_rng(5).integers(-9, 28, (5, 250), dtype=np.int32)
    want = reference(x)
    for device in krn.devices():
        out = np.zeros_like(x)
        kernel[device](x, out)
        np.testing.assert_array_equal(out, want, err_msg=f"integer {name} on {device}")
