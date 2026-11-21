from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...types.numbers.floating import fp
from ._jacobi_root import _jacobi_root
from ._jacobi_weight import _jacobi_weight


@kernel
def _jacobi_nodes[F: fp](index: Vector[F], alpha: F, beta: F):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _jacobi_root(n, alpha, beta, nf, index[i])
        x_out[i] = x
        w_out[i] = _jacobi_weight(n, alpha, beta, nf, x)
    return x_out, w_out
