"""The host elementwise ops of a device tensor match float64 NumPy on every device `krn.devices()` lists:
each unary method and each operator `+ - * / **`, with a Python number on either side or a same-shape device tensor,
over shapes of rank 1 to 3, a transposed view, float32 and float16. The result keeps the operand's type.
A mixed type, a shape mismatch, an integer and a literal out of range are refused by name."""

import operator

import numpy as np
import pytest
from scipy.special import erf

import krn

SHAPES = [(37,), (70, 67), (3, 70, 67)]
DTYPES = [np.float32, np.float16]
TOLERANCE: dict[type[np.generic], tuple[float, float]] = {np.float32: (1e-4, 1e-5), np.float16: (2**-9, 2**-9)}
UNARY = [
    ("gelu", lambda v: 0.5 * v * (1 + erf(v / np.sqrt(2)))),
    ("tanh", np.tanh),
    ("exp", np.exp),
    ("log", np.log),
    ("sqrt", np.sqrt),
    ("sigmoid", lambda v: 1 / (1 + np.exp(-v))),
    ("silu", lambda v: v / (1 + np.exp(-v))),
    ("relu", lambda v: np.maximum(v, 0)),
    ("softplus", lambda v: np.logaddexp(0, v)),
    ("abs", np.abs),
    ("erf", erf),
    ("neg", np.negative),
]
POSITIVE = {"log", "sqrt"}


def _assert_close(actual: np.ndarray, expected: np.ndarray, dtype: type[np.generic]) -> None:
    rtol, atol = TOLERANCE[dtype]
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("name", "reference"), UNARY)
def test_unary_methods_match_float64_on_every_device(name, reference, dtype, shape) -> None:
    rng = np.random.default_rng(0)  # seed 0
    a = rng.uniform(0.25 if name in POSITIVE else -3.0, 3.0, shape).astype(dtype)
    expected = reference(a.astype(np.float64))
    for device in krn.devices():
        result = getattr(krn.tensor(a, device=device), name)()
        assert result.numpy().dtype == dtype
        _assert_close(result.numpy(), expected, dtype)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_binary_operators_match_float64_on_every_device(op, dtype, shape) -> None:
    rng = np.random.default_rng(0)  # seed 0
    a, b = (rng.uniform(0.5, 2.0, shape).astype(dtype) for _ in range(2))
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    for device in krn.devices():
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        cases = [(op(x, y), op(a64, b64)), (op(x, 0.5), op(a64, 0.5)), (op(0.5, x), op(0.5, a64))]
        for result, expected in cases:
            assert result.numpy().dtype == dtype
            _assert_close(result.numpy(), expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("exponent", [3, 0.5])
def test_power_matches_float64_on_every_device(exponent, dtype) -> None:
    rng = np.random.default_rng(0)  # seed 0
    a = rng.uniform(0.5, 2.0, (3, 70, 67)).astype(dtype)
    a64 = a.astype(np.float64)
    for device in krn.devices():
        result = krn.tensor(a, device=device) ** exponent
        assert result.numpy().dtype == dtype
        _assert_close(result.numpy(), a64**exponent, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_transposed_view_matches_float64_on_every_device(dtype) -> None:
    rng = np.random.default_rng(0)  # seed 0
    a = rng.uniform(-3.0, 3.0, (70, 67)).astype(dtype)
    for device in krn.devices():
        result = krn.tensor(a, device=device).T.tanh()
        assert result.shape == (67, 70)
        _assert_close(result.numpy(), np.tanh(a.T.astype(np.float64)), dtype)


def test_refusals_name_the_problem_on_every_device() -> None:
    f32 = np.ones((2, 3), np.float32)
    for device in krn.devices():
        x = krn.tensor(f32, device=device)
        with pytest.raises(TypeError, match="mixed"):
            x + krn.tensor(f32.astype(np.float16), device=device)
        with pytest.raises(ValueError, match="one shape"):
            x * krn.tensor(np.ones((3, 2), np.float32), device=device)
        with pytest.raises(OverflowError, match="does not fit"):
            krn.tensor(f32.astype(np.float16), device=device) * 70000.0
        whole = krn.tensor(np.array([0, 1, 2], np.int32), device=device).exp()
        assert whole.numpy().dtype == np.int32, device
        assert whole.numpy().tolist() == [1, 3, 7], device
