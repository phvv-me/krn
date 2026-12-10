"""Correctness folder N5: the float64 sine, and the error of a float32 result in units of the float32 spacing at the
exact value (ULP), as the krn tests of the libm rows measure it.

The inputs are float32, exact in float64, so the reference is the true value up to one float64 rounding. A result's ULP
error is the distance from the result to the reference divided by the float32 spacing at the reference.
"""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare

# The ULP bound each device states for its precise sin, by vendor: the printed figure of math/__init__.py plus half of
# its last printed digit, as the krn tests compare it. apple_m4 and the CPU host are exhaustive over the test's domain,
# and card round C6 is exhaustive for nv. A vendor with no entry states no bound.
STATED_ULP = {"apple": 3.455, "cpu": 0.84585, "nv": 1.505}


def reference(x: np.ndarray) -> np.ndarray:
    """The float64 value of sin(x) for each element."""
    return np.sin(x.astype(np.float64))
