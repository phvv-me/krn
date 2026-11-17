"""A module-qualified call that returns a tuple unpacks in a kernel, as a bare imported name does:
`a, b = math.frexp(x)` matches NumPy's frexp on every device `krn.devices()` lists."""

import numpy as np

import krn
from tests.kernels import module_calls as kernels


def test_qualified_frexp_unpacks_into_mantissa_and_exponent_on_every_device() -> None:
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.standard_normal(300).astype(np.float32) * 10, np.array([0.0, 1.0, -3.5], np.float32)])
    expected_mantissa, expected_exponent = np.frexp(x)
    for device in krn.devices():
        mantissa, exponent = np.zeros_like(x), np.zeros(x.shape, np.int32)
        kernels.split[device](x, mantissa, exponent)
        np.testing.assert_array_equal(mantissa, expected_mantissa)
        np.testing.assert_array_equal(exponent, expected_exponent)
