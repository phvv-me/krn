import numpy as np

from ...frontend.tensor import Tensor
from ._genlaguerre_nodes import _genlaguerre_nodes
from .launch_rule import launch_rule


def roots_genlaguerre(n: int, alpha: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Laguerre nodes and weights for weight x**alpha e**(-x) on [0, inf), as
    scipy.special.roots_genlaguerre(n, alpha): ascending nodes, weights summing to Gamma(alpha + 1). Requires
    alpha > -1."""
    if not alpha > -1.0:
        raise ValueError(f"the generalized Laguerre rule needs alpha > -1, got alpha = {alpha}")
    return launch_rule(_genlaguerre_nodes, n, dtype, device, alpha)
