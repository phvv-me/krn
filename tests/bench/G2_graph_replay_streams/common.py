"""Correctness folder G2: the float64 reference of the chain (2x + 1) squared, over float32 inputs.

The inputs are float32, exact in float64, so the reference is the true square of the affine map up to one float64
rounding. The kernels round to float32 once per operation, so the check's relative bound covers them. The reference has
the input's shape and is float64.
"""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def reference(x: np.ndarray) -> np.ndarray:
    """The float64 value of (2x + 1)^2 for each element of x."""
    return (2.0 * x.astype(np.float64) + 1.0) ** 2
