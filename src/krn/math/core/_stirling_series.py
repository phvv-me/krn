from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _stirling_series[F: fp](z: F) -> F:
    """The Stirling remainder c(z) of log(gamma(z)) = (z - 1/2) log z - z + log(2 pi)/2 + c(z), by its series through
    1/z**13 (the Bernoulli terms B2 to B14); for z >= 10 the next term is below 1e-16. In powers of 1/z**2 the terms
    alternate in sign, so the coefficients alternate too."""
    inverse = 1.0 / z
    squared = inverse * inverse
    return inverse * math.polyval(
        squared,
        (
            0.08333333333333333,
            -0.002777777777777778,
            0.0007936507936507937,
            -0.0005952380952380952,
            0.0008417508417508417,
            -0.0019175269175269175,
            0.0064102564102564105,
        ),
    )
