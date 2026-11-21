from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._airy_scaled import _airy_scaled


@operation
def airye[F: fp](x: F) -> tuple[F, F, F, F]:
    """The exponentially scaled Airy functions (Ai e**zeta, Ai' e**zeta, Bi e**-zeta, Bi' e**-zeta) with zeta = 2/3
    x**1.5 for x at least 0, and the unscaled values for x below 0 (scipy airye).

    Approximate, with the bounds of `airy` below 0.5 (scipy's airye is NaN for Ai and Ai' below zero, so the reference
    there is airy's own values), and relative 1e-5 above 0.5 on apple_m4 (the measured worst is 2.6e-6 in float32),
    relative 1e-13 above 0.5 on neon (the measured worst is 6.4e-14).
    """
    return _airy_scaled(x)
