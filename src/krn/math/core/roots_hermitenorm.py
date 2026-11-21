import numpy as np

from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
from ._hermite_christoffel import _hermite_christoffel
from ._hermite_root import _hermite_root
from .launch_rule import launch_rule


@kernel
def _hermitenorm_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _hermite_root(n, nf, index[i])
        x_out[i] = 1.4142135623730951 * x
        w_out[i] = 1.4142135623730951 * _hermite_christoffel(n, x)
    return x_out, w_out


def roots_hermitenorm(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Hermite nodes and weights for the probabilists' weight e**(-x**2 / 2), as
    scipy.special.roots_hermitenorm(n): the nodes sqrt(2) times those of roots_hermite, and weights sqrt(2) times
    theirs, which sum to sqrt(2 pi)."""
    return launch_rule(_hermitenorm_nodes, n, dtype, device)
