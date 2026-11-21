"""Entropy, divergence, robust-loss and Box-Cox functions of scipy.special. Each is plain krn code over the strict
primitives of `krn.math`, so every target that runs those runs these, and each keeps scipy's special cases."""

from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._exprel import _exprel


@Unary
@operation
def exprel[F: fp](x: F) -> F:
    """(e**x - 1) / x, which tends to one at zero; infinity at positive infinity and zero at negative infinity.

    Precise, measured on apple_m4 over a dense grid of float32 values: 3 ulp.
    """
    return _exprel(x)
