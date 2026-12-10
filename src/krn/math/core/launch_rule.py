import numpy as np

from ...frontend.kernel import Kernel
from ...runtime.api import Device


def launch_rule[**P, R](rule: Kernel[P, R], n: int, dtype: type, device: Device | None, *scalars: float) -> R:
    """Run a rule kernel on `device` (the default device when None) over the node index of length n, with the rule's
    scalar parameters converted to the same dtype."""
    if n < 1:
        raise ValueError(f"a quadrature rule needs at least one node, got n = {n}")
    arguments = (np.arange(n, dtype=dtype), *(dtype(value) for value in scalars))
    if device is None:
        return rule(*arguments)
    with device:
        return rule(*arguments)
