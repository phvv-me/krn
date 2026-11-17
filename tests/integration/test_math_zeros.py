"""The real zeros of Ai, Bi and the Bessel functions, as scipy.special's ai_zeros, bi_zeros, jn_zeros, yn_zeros,
jnp_zeros, ynp_zeros, jnyn_zeros, y0_zeros, y1_zeros, y1p_zeros and jnjnp_zeros, on every device `krn.devices()` lists.
Zeros are bounded relative to max(|x|, 1), so the values at the zeros are too. Float32 zeros are bounded by 5e-6
(measured 9e-8 relative); float64 zeros by 1e-12 (measured below 2e-15 on neon). The float64 zeros of Y_0, Y_1 and
Y_1' are bounded by 5e-8, since scipy's own values there are 1.9e-8 off (mpmath at 40 digits puts krn within 5e-15).
A target without FLOAT64 refuses float64 by name, with its remedy."""

from types import FunctionType

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.frontend.tensor import Tensor
from krn.math import zeros as Z

SIZES = (1, 2, 3, 5, 10, 20, 40)
NT = (1, 4, 10, 20)
ORDERS = (0, 1, 2, 5)
F32 = 5e-6
F64 = 1e-12
Y_PAIR_F64 = 5e-8


def _as_tuple(result: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    return result if isinstance(result, tuple) else (result,)


def _assert_arrays(arrays: tuple[Tensor, ...], wants: tuple[np.ndarray, ...], tol: float, label: str) -> None:
    for got, want in zip(arrays, wants, strict=True):
        expected = np.real(np.asarray(want)).astype(np.float64)
        scale = np.maximum(np.abs(expected), 1.0)
        assert np.all(np.abs(got.numpy().astype(np.float64) - expected) <= tol * scale), label


def _check_devices(
    ours: FunctionType,
    args: tuple[int, ...],
    wants: tuple[np.ndarray, ...],
    tol64: float,
) -> None:
    label = f"{ours.__name__}{args}"
    for device in krn.devices():
        _assert_arrays(_as_tuple(ours(*args, dtype=np.float32, device=device)), wants, F32, label)
        if Feature.FLOAT64 in device.target.features:
            _assert_arrays(_as_tuple(ours(*args, dtype=np.float64, device=device)), wants, tol64, label)
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                ours(*args, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize(("ours", "reference"), ((Z.ai_zeros, sp.ai_zeros), (Z.bi_zeros, sp.bi_zeros)))
def test_airy_zeros_match_scipy_on_every_device(ours, reference) -> None:
    for nt in SIZES:
        _check_devices(ours, (nt,), reference(nt), 1e-10)


@pytest.mark.parametrize(
    ("ours", "reference"),
    ((Z.jn_zeros, sp.jn_zeros), (Z.yn_zeros, sp.yn_zeros), (Z.jnp_zeros, sp.jnp_zeros), (Z.ynp_zeros, sp.ynp_zeros)),
)
def test_bessel_zeros_match_scipy_on_every_device(ours, reference) -> None:
    for order in ORDERS:
        for nt in NT:
            _check_devices(ours, (order, nt), (reference(order, nt),), F64)


@pytest.mark.parametrize(
    ("ours", "reference"),
    (
        (Z.jn_zeros, sp.jn_zeros),
        (Z.yn_zeros, sp.yn_zeros),
        (Z.jnp_zeros, sp.jnp_zeros),
        (Z.ynp_zeros, sp.ynp_zeros),
    ),
)
def test_bessel_zeros_at_large_order_match_scipy_on_every_device(ours, reference) -> None:
    for order in (20, 50):
        _check_devices(ours, (order, 5), (reference(order, 5),), F64)


@pytest.mark.parametrize("order", (0, 2))
def test_jnyn_zeros_match_scipy_on_every_device(order: int) -> None:
    for nt in NT:
        _check_devices(Z.jnyn_zeros, (order, nt), sp.jnyn_zeros(order, nt), F64)


@pytest.mark.parametrize(
    ("ours", "reference"),
    (
        (Z.y0_zeros, sp.y0_zeros),
        (Z.y1_zeros, sp.y1_zeros),
        (Z.y1p_zeros, sp.y1p_zeros),
    ),
)
def test_y_pair_zeros_match_scipy_on_every_device(ours, reference) -> None:
    for nt in NT:
        _check_devices(ours, (nt,), reference(nt), Y_PAIR_F64)


@pytest.mark.parametrize("nt", (1, 2, 3, 5, 10, 12, 20))
def test_jnjnp_zeros_match_scipy_on_every_device(nt: int) -> None:
    _check_devices(Z.jnjnp_zeros, (nt,), sp.jnjnp_zeros(nt), F64)


@pytest.mark.parametrize("ours", (Z.jn_zeros, Z.yn_zeros, Z.jnp_zeros, Z.ynp_zeros, Z.jnyn_zeros))
def test_a_negative_order_is_refused(ours) -> None:
    with pytest.raises(ValueError, match="order n >= 0"):
        ours(-1, 3)
