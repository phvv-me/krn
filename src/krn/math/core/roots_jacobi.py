import numpy as np

from ...frontend.tensor import Tensor
from ._jacobi_nodes import _jacobi_nodes
from .launch_rule import launch_rule


def roots_jacobi(n: int, alpha: float, beta: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Jacobi nodes and weights for weight (1 - x)**alpha (1 + x)**beta on [-1, 1], as
    scipy.special.roots_jacobi(n, alpha, beta): ascending nodes. Requires alpha > -1 and beta > -1."""
    if not (alpha > -1.0 and beta > -1.0):
        raise ValueError(f"the Jacobi rule needs alpha > -1 and beta > -1, got alpha = {alpha}, beta = {beta}")
    return launch_rule(_jacobi_nodes, n, dtype, device, alpha, beta)
