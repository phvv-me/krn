import numpy as np

from ._base import Tensor, empty_like, items, kernel
from ._hermite_christoffel import _hermite_christoffel
from ._hermite_root import _hermite_root
from .launch_rule import launch_rule


@kernel
def _hermite_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _hermite_root(n, nf, index[i])
        x_out[i] = x
        w_out[i] = _hermite_christoffel(n, x)
    return x_out, w_out


def roots_hermite(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Hermite nodes and weights for weight e**(-x**2), as scipy.special.roots_hermite(n): ascending
    nodes, weights summing to sqrt(pi)."""
    return launch_rule(_hermite_nodes, n, dtype, device)
