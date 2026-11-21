import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import empty_like
from ...frontend.tensor import Tensor
from .launch_rule import launch_rule


@kernel
def _sh_chebyu_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = (1.0 - math.cos(theta)) * 0.5
        s = math.sin(theta)
        w_out[i] = 3.141592653589793 / (nf + 1.0) * s * s * 0.25
    return x_out, w_out


def roots_sh_chebyu(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Chebyshev rule of the second kind on [0, 1] for weight sqrt(x (1 - x)), as
    scipy.special.roots_sh_chebyu(n): nodes (1 - cos((k + 1) pi / (n + 1))) / 2 and weights pi / (4 (n + 1)) sin**2."""
    return launch_rule(_sh_chebyu_nodes, n, dtype, device)
