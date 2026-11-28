import numpy as np

from ._base import Tensor, empty_like, items, kernel
from ._legendre_root import _legendre_root
from ._legendre_weight import _legendre_weight
from .launch_rule import launch_rule


@kernel
def _legendre_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _legendre_root(n, nf, index[i])
        x_out[i] = x
        w_out[i] = _legendre_weight(n, nf, x)
    return x_out, w_out


def roots_legendre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Legendre nodes and weights, as scipy.special.roots_legendre(n): ascending nodes, weights
    summing to 2."""
    return launch_rule(_legendre_nodes, n, dtype, device)
