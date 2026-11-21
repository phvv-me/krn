import numpy as np

from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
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
    summing to 2. Measured against scipy on n up to 64: float64 on neon nodes within 2e-16 and weights within 4e-12;
    float32 on apple_m4 and neon nodes within 4e-8 and weights within 3.3e-5 relative."""
    return launch_rule(_legendre_nodes, n, dtype, device)
