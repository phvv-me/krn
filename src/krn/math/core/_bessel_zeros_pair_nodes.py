from ._base import Vector, empty_like, fp, items, kernel
from ._bessel_value import _bessel_value
from ._bessel_zero import _bessel_zero


@kernel
def _bessel_zeros_pair_nodes[F: fp](
    index: Vector[F],
    order: F,
    family: F,
    pair_order: F,
    pair_family: F,
    tol: F,
) -> tuple[Vector[F], Vector[F]]:
    z_out = empty_like(index)
    v_out = empty_like(index)
    for i in items(index):
        z = _bessel_zero(index[i] + 1.0, order, family, tol)
        z_out[i] = z
        v_out[i] = _bessel_value(z, pair_order, pair_family)
    return z_out, v_out
