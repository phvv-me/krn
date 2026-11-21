"""The Gauss quadrature nodes and weights of scipy.special's roots_* functions, as host functions that return the node
and weight arrays as device tensors, in ascending node order. Each family is a kernel with one item per node. The node
index is read from a carrier array of length n (its dtype is the precision of the result), so the returned arrays take
their shape from the carrier. The Chebyshev and shifted Chebyshev families are closed forms; Legendre nodes are Newton's
iteration on P_n from Tricomi's starting guess, eight fixed steps, with weights 2 / ((1 - x**2) P_n'(x)**2)."""

import numpy as np

from ...frontend.kernel import Kernel
from ...runtime.api import Device


def launch_rule[**P, R](rule: Kernel[P, R], n: int, dtype: type, device: Device | None, *scalars: float) -> R:
    """Run a rule kernel on `device` (the default device when None) over the node index of length n, with the rule's
    scalar parameters converted to the same dtype."""
    if n < 1:
        raise ValueError(f"a quadrature rule needs at least one node, got n = {n}")
    arguments = (np.arange(n, dtype=dtype), *(dtype(value) for value in scalars))
    return rule(*arguments) if device is None else rule[device](*arguments)
