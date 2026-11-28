from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .jv import jv
from .yv import yv


@operation
def _bessel_value[F: fp](x: F, order: F, family: F) -> F:
    """The function of the family at x: Y_order (0), J_order' (1), Y_order' (2) or J_order (3). The derivatives use
    f' = (order / x) f - f_(order + 1), for f = J or Y."""
    jn = jv(order, x)
    jn_next = jv(order + 1.0, x)
    yn = yv(order, x)
    yn_next = yv(order + 1.0, x)
    return (
        yn
        if family < 0.5
        else (order / x) * jn - jn_next
        if family < 1.5
        else (order / x) * yn - yn_next
        if family < 2.5
        else jn
    )
