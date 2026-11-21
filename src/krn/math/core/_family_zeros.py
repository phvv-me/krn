from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...frontend.tensor import Tensor
from ...types.numbers.floating import fp
from ._bessel_zero import _bessel_zero
from ._settle_tolerance import _settle_tolerance
from .launch_rule import launch_rule


@kernel
def _bessel_zeros_nodes[F: fp](index: Vector[F], order: F, family: F, tol: F):
    z_out = empty_like(index)
    for i in items(index.shape[0]):
        z_out[i] = _bessel_zero(index[i] + 1.0, order, family, tol)
    return z_out


def _family_zeros(order: int, family: int, nt: int, dtype: type, device) -> Tensor:
    return launch_rule(_bessel_zeros_nodes, nt, dtype, device, float(order), float(family), _settle_tolerance(dtype))
