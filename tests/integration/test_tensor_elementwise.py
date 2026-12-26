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
    rng = np.random.default_rng(0)
    a = rng.uniform(0.25 if name in POSITIVE else -3.0, 3.0, shape).astype(dtype)
    expected = reference(a.astype(np.float64))
    for device in krn.devices():
        result = getattr(krn.tensor(a, device=device), name)()
        assert result.numpy().dtype == dtype
        _assert_close(result.numpy(), expected, dtype)
