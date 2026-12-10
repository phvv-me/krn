"""Correctness folder N4: the float64 reciprocal square root, and the error of a float32 result in units of the float32
spacing at the exact value (ULP), as the krn tests of the approximate forms measure it.

The inputs are float32, exact in float64, so the reference is the true value up to one float64 rounding. A result's
ULP error is the distance from the result to the reference divided by the float32 spacing at the reference, so one ULP
is the distance between adjacent float32 values near the reference.
"""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare

# The ULP bound each device states for its approximate fast.rsqrt, by vendor. Apple's form is measured at 0.75 ULP and
# states 0.82 (krn's fast.rsqrt docstring and the N4 tests in tests/integration/test_ulp_accuracy.py). A vendor with no
# entry states no bound, so its maximum is not claimed.
STATED_ULP = {"apple": 0.82}


def reference(x: np.ndarray) -> np.ndarray:
    """The float64 value of 1 / sqrt(x) for each element."""
    with np.errstate(divide="ignore"):
        return 1.0 / np.sqrt(x.astype(np.float64))
