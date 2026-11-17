"""The associated Legendre function of general degree, lpmv, as scipy.special's, on the measured region of the series:
float64 on x in [-0.7, 0.99] and degree v up to 10 within relative 1e-8 (measured 1.9e-9); float32 near x = 1 (x in
{0.9, 0.99}) within 1e-5 (measured 4.2e-6). Outside the region the series is not accurate, as the module states. A
target without FLOAT64 refuses float64 by name, with its remedy."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import lpmv

F64_X = np.array([-0.7, -0.5, -0.2, 0.0, 0.3, 0.7, 0.9, 0.99])
F32_X = np.array([0.9, 0.99])


@pytest.mark.parametrize("m", (0, 1, 2, 5))
@pytest.mark.parametrize("v", (0.5, 2.0, 2.5, 5.5, 7.3, 10.0))
def test_lpmv_matches_scipy_on_every_device(m: int, v: float) -> None:
    want64 = sp.lpmv(m, v, F64_X)
    want32 = sp.lpmv(m, v, F32_X)
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            got = lpmv(m, v, F64_X, dtype=np.float64, device=device).numpy()
            assert np.all(np.abs(got - want64) <= 1e-8 * np.maximum(np.abs(want64), 1.0)), (m, v)
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                lpmv(m, v, F64_X, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)
        got32 = lpmv(m, v, F32_X, dtype=np.float32, device=device).numpy().astype(np.float64)
        assert np.all(np.abs(got32 - want32) <= 1e-5 * np.maximum(np.abs(want32), 1.0)), (m, v)


@pytest.mark.parametrize(
    ("x", "v", "dtype"),
    (
        (-0.9, 0.5, np.float64),
        (1.5, 0.5, np.float64),
        (0.5, 13.0, np.float64),
        (0.5, 0.5, np.float32),
        (0.95, 12.0, np.float32),
    ),
)
def test_lpmv_is_nan_outside_the_validated_region(x: float, v: float, dtype: type) -> None:
    for device in krn.devices():
        if dtype is np.float64 and Feature.FLOAT64 not in device.target.features:
            continue
        got = lpmv(2, v, np.array([x]), dtype=dtype, device=device).numpy()
        assert np.isnan(got).all(), (x, v, dtype)


def test_a_negative_order_is_refused() -> None:
    with pytest.raises(ValueError, match="order m >= 0"):
        lpmv(-1, 0.5, F64_X)
