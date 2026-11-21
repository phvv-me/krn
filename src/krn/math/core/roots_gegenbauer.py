import numpy as np

from ...frontend.tensor import Tensor
from ._jacobi_nodes import _jacobi_nodes
from .launch_rule import launch_rule


def roots_gegenbauer(n: int, alpha: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Gegenbauer nodes and weights for weight (1 - x**2)**(alpha - 1/2) on [-1, 1], as
    scipy.special.roots_gegenbauer(n, alpha): the Jacobi rule with alpha = beta = alpha - 1/2. Requires alpha > -1/2."""
    if not alpha > -0.5:
        raise ValueError(f"the Gegenbauer rule needs alpha > -1/2, got alpha = {alpha}")
    return launch_rule(_jacobi_nodes, n, dtype, device, alpha - 0.5, alpha - 0.5)
