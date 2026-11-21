from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...types.numbers.floating import fp
from ._bessel_value import _bessel_value
from ._bessel_zero import _bessel_zero


@kernel
def _bessel_zeros_pair_nodes[F: fp](index: Vector[F], order: F, family: F, pair_order: F, pair_family: F, tol: F):
    z_out = empty_like(index)
    v_out = empty_like(index)
    for i in items(index.shape[0]):
        z = _bessel_zero(index[i] + 1.0, order, family, tol)
        z_out[i] = z
        v_out[i] = _bessel_value(z, pair_order, pair_family)
    return z_out, v_out
