import numpy as np

from ... import math
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._jacobi_root import _jacobi_root
from ._jacobi_weight import _jacobi_weight
from .launch_rule import launch_rule


@kernel
def _sh_jacobi_nodes[F: fp](index: Vector[F], alpha: F, beta: F):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    scale = math.exp(-(alpha + beta + 1.0) * 0.6931471805599453)
    for i in items(index.shape[0]):
        x = _jacobi_root(n, alpha, beta, nf, index[i])
        x_out[i] = (1.0 + x) * 0.5
        w_out[i] = _jacobi_weight(n, alpha, beta, nf, x) * scale
    return x_out, w_out


def roots_sh_jacobi(n: int, p: float, q: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point shifted Gauss-Jacobi nodes and weights on [0, 1] for weight x**(q - 1) (1 - x)**(p - q), as
    scipy.special.roots_sh_jacobi(n, p, q): nodes (1 + t) / 2 of the Jacobi rule with alpha = p - q (the exponent of
    1 - t) and beta = q - 1 (the exponent of 1 + t), and weights scaled by 2**(-p). Requires q > 0 and p - q > -1."""
    if not (q > 0.0 and p - q > -1.0):
        raise ValueError(f"the shifted Jacobi rule needs q > 0 and p - q > -1, got p = {p}, q = {q}")
    return launch_rule(_sh_jacobi_nodes, n, dtype, device, p - q, q - 1.0)
