from ... import math
from ..._internals.operation import operation
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...types.numbers.floating import fp
from ._airy_zero import _airy_zero
from .airy import airy


@operation
def _airy_zero_row[F: fp](k: F, first: F) -> tuple[F, F, F, F]:
    """One row of scipy's ai_zeros (first = 0) or bi_zeros (first = 2): the k-th zero z of the function, the k-th
    zero zp of its derivative, the function at zp, and the derivative at z."""
    z = _airy_zero(k, first)
    zp = _airy_zero(k, first + 1.0)
    ai_zp, _, bi_zp, _ = airy(zp)
    _, aip_z, _, bip_z = airy(z)
    is_ai = first < 0.5
    return z, zp, math.where(is_ai, ai_zp, bi_zp), math.where(is_ai, aip_z, bip_z)


@kernel
def _airy_zeros_nodes[F: fp](index: Vector[F], first: F):
    z_out = empty_like(index)
    zp_out = empty_like(index)
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index.shape[0]):
        z, zp, value, slope = _airy_zero_row(index[i] + 1.0, first)
        z_out[i] = z
        zp_out[i] = zp
        value_out[i] = value
        slope_out[i] = slope
    return z_out, zp_out, value_out, slope_out
