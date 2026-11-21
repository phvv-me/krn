import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
from .launch_rule import launch_rule


@kernel
def _chebys_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = -2.0 * math.cos(theta)
        s = math.sin(theta)
        w_out[i] = 2.0 * 3.141592653589793 / (nf + 1.0) * s * s
    return x_out, w_out


def roots_chebys(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Chebyshev rule of the second kind for weight sqrt(4 - x**2) on [-2, 2], as scipy.special.roots_chebys(n):
    nodes -2 cos((k + 1) pi / (n + 1)) and weights 2 pi / (n + 1) sin**2."""
    return launch_rule(_chebys_nodes, n, dtype, device)
