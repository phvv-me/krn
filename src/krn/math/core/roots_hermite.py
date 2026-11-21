import numpy as np

from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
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
    nodes, weights summing to sqrt(pi). Nodes from the Plancherel-Rotach start and Newton on the orthonormal H_n;
    weights from Christoffel's formula. Measured against scipy on n up to 64: float64 on neon nodes within 2e-15 and
    weights within 5e-13; float32 on apple_m4 and neon nodes within 6e-7, and weights within 1e-4 relative wherever
    float32 holds them (the outer weights are near 1e-50 and underflow, as float32 cannot represent them)."""
    return launch_rule(_hermite_nodes, n, dtype, device)
