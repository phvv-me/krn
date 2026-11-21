import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
from .launch_rule import launch_rule


@kernel
def _sh_chebyt_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x_out[i] = (1.0 - math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))) * 0.5
        w_out[i] = 3.141592653589793 / nf
    return x_out, w_out


def roots_sh_chebyt(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Chebyshev rule of the first kind on [0, 1] for weight 1 / sqrt(x (1 - x)), as
    scipy.special.roots_sh_chebyt(n): nodes (1 - cos((2k + 1) pi / (2n))) / 2 and weights pi / n."""
    return launch_rule(_sh_chebyt_nodes, n, dtype, device)
