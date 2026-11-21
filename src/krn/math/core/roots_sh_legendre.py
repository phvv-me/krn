import numpy as np

from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
from ._legendre_root import _legendre_root
from ._legendre_weight import _legendre_weight
from .launch_rule import launch_rule


@kernel
def _sh_legendre_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _legendre_root(n, nf, index[i])
        x_out[i] = (1.0 + x) * 0.5
        w_out[i] = _legendre_weight(n, nf, x) * 0.5
    return x_out, w_out


def roots_sh_legendre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Gauss-Legendre rule on [0, 1], as scipy.special.roots_sh_legendre(n): nodes (1 + x) / 2 of
    roots_legendre, and weights that sum to 1."""
    return launch_rule(_sh_legendre_nodes, n, dtype, device)
