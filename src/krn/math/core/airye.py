from ._airy_scaled import _airy_scaled
from ._base import fp, operation


@operation
def airye[F: fp](x: F) -> tuple[F, F, F, F]:
    """The exponentially scaled Airy functions (Ai e**zeta, Ai' e**zeta, Bi e**-zeta, Bi' e**-zeta) with zeta = 2/3
    x**1.5 for x at least 0, and the unscaled values for x below 0 (scipy airye)."""
    return _airy_scaled(x)
