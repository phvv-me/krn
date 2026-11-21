import numpy as np

from ...frontend.tensor import Tensor
from ._genlaguerre_nodes import _genlaguerre_nodes
from .launch_rule import launch_rule


def roots_laguerre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Laguerre nodes and weights for weight e**(-x) on [0, inf), as scipy.special.roots_laguerre(n):
    ascending nodes, weights summing to 1. Newton on the orthonormal Laguerre function from the Hilb start; Christoffel
    weights. Measured against scipy: see the test file."""
    return launch_rule(_genlaguerre_nodes, n, dtype, device, 0.0)
