"""The Fresnel integrals of `krn.math` on every device `krn.devices()` lists, against scipy.special.fresnel in float64
over a dense grid of float32 inputs and the edge values. The float32 bounds are the worst absolute errors measured on
apple_m4, rounded up (5e-7 for |x| at most 1.6, 2.5e-6 for 1.6 to 5 and 2e-7 beyond 5), and they are the figures the
docstring of `krn.math.fresnel` states. A device with 64-bit floats also runs the grid in float64 against an absolute
gate: 1e-12 for |x| at most 1e3 (the worst measured on neon there is 3.3e-14), and 4e-12 beyond, because scipy's own
error reaches 3.1e-12 on 1e3 to 1e5 (mpmath agrees with krn there to 4e-16 at the points checked, so the gate is set by
the reference and not by krn). A device without 64-bit floats asserts the named refusal."""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

F64_ABSOLUTE_NEAR = 1e-12  # |x| at most 1e3, the 3.3e-14 measured on neon
F64_ABSOLUTE_FAR = 4e-12  # beyond 1e3, where scipy itself is off by 3.1e-12 (mpmath checked)
AXIS = np.unique(
    np.concatenate(
        [
            np.linspace(-10.0, 10.0, 4001),
            np.geomspace(1e-6, 1e5, 2000),
            -np.geomspace(1e-6, 1e5, 2000),
            [0.0, 1.6, -1.6, 5.0, -5.0, np.inf, -np.inf, np.nan],
        ]
    )
).astype(np.float32)


@kernel
def fresnel_each[F: T.fp](x: Vector[F], s_out: Vector[F], c_out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        s, c = math.fresnel(x[i])
        s_out[i] = s
        c_out[i] = c


def _float32_bound(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return np.where(a <= 1.6, 5e-7, np.where(a <= 5.0, 2.5e-6, 2e-7))


def _assert_within(x: np.ndarray, got: np.ndarray, expected: np.ndarray, bound, label: str) -> None:
    """Equal or both NaN, or within `bound` absolutely of a finite expected value."""
    got64 = got.astype(np.float64)
    exact = (got64 == expected) | (np.isnan(got64) & np.isnan(expected))
    with np.errstate(invalid="ignore"):
        close = np.isfinite(expected) & (np.abs(got64 - expected) <= bound)
    bad = ~(exact | close)
    assert not bad.any(), (label, list(zip(x[bad], got64[bad], expected[bad], strict=True))[:8])


def _run(device, x: np.ndarray, dtype) -> tuple[np.ndarray, np.ndarray]:
    s = np.zeros(x.size, dtype)
    c = np.zeros(x.size, dtype)
    fresnel_each[device](x.astype(dtype), s, c, launch=Items(x.size))
    return s, c


def test_fresnel_integrals_on_every_device() -> None:
    x64 = AXIS.astype(np.float64)
    expected_s, expected_c = sp.fresnel(x64)
    bound = _float32_bound(x64)
    for device in krn.devices():
        arch = device.target.arch
        s, c = _run(device, AXIS, np.float32)
        _assert_within(x64, s, expected_s, bound, f"S float32 on {arch}")
        _assert_within(x64, c, expected_c, bound, f"C float32 on {arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                _run(device, x64, np.float64)
            continue
        s, c = _run(device, x64, np.float64)
        gate = np.where(np.abs(x64) <= 1e3, F64_ABSOLUTE_NEAR, F64_ABSOLUTE_FAR)
        _assert_within(x64, s, expected_s, gate, f"S float64 on {arch}")
        _assert_within(x64, c, expected_c, gate, f"C float64 on {arch}")
