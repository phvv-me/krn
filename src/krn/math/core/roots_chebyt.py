import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
from .launch_rule import launch_rule


@kernel
def _chebyt_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x_out[i] = -math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))
        w_out[i] = 3.141592653589793 / nf
    return x_out, w_out


def roots_chebyt(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Gauss-Chebyshev rule of the first kind for weight 1 / sqrt(1 - x**2), as scipy.special.roots_chebyt(n): the
    closed-form nodes -cos((2k + 1) pi / (2n)) and the constant weights pi / n."""
    return launch_rule(_chebyt_nodes, n, dtype, device)
