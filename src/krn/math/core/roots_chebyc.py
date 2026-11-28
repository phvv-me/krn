import numpy as np

from ._base import Tensor, empty_like, items, kernel, math
from .launch_rule import launch_rule


@kernel
def _chebyc_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x_out[i] = -2.0 * math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))
        w_out[i] = 2.0 * 3.141592653589793 / nf
    return x_out, w_out


def roots_chebyc(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Chebyshev rule for weight 1 / sqrt(4 - x**2) on [-2, 2], as scipy.special.roots_chebyc(n): nodes
    -2 cos((2k + 1) pi / (2n)) and weights 2 pi / n."""
    return launch_rule(_chebyc_nodes, n, dtype, device)
