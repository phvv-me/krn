from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._stirling_series import _stirling_series


@operation
def _beta_stirling_step[F: fp](y: F) -> F:
    """c(y) - c(y + 1) = (y + 1/2) log(1 + 1/y) - 1, the step of the Stirling remainder c. Above 1 it is the series
    atanh(w) / w - 1 in w = 1 / (2y + 1), whose terms are positive, so it has no cancellation; below 1 it is the
    difference itself."""
    w = 1.0 / (2.0 * y + 1.0)
    squared = w * w
    series = squared * math.polyval(
        squared,
        (
            0.3333333333333333,
            0.2,
            0.14285714285714285,
            0.1111111111111111,
            0.09090909090909091,
            0.07692307692307693,
            0.06666666666666667,
            0.058823529411764705,
            0.05263157894736842,
            0.047619047619047616,
            0.043478260869565216,
            0.04,
            0.037037037037037035,
            0.034482758620689655,
            0.03225806451612903,
            0.030303030303030304,
        ),
    )
    direct = (y + 0.5) * math.log1p(1.0 / y) - 1.0
    return math.where(y < 1.0, direct, series)


@operation
def _beta_stirling[F: fp](z: F) -> F:
    """The Stirling remainder c(z) of log(gamma(z)) = (z - 1/2) log z - z + log(2 pi) / 2 + c(z), for z > 0, to the
    rounding of its own terms: z is shifted up by one until it reaches 10, adding each step of _beta_stirling_step,
    and the asymptotic series of _stirling_series takes the rest."""
    total = z * 0.0
    y = z
    for _ in range(10):
        below = y < 10.0
        step = _beta_stirling_step(y)
        total = total + math.where(below, step, z * 0.0)
        y = math.where(below, y + 1.0, y)
    return total + _stirling_series(y)
