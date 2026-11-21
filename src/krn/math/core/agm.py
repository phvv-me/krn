from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def agm[F: fp](a: F, b: F) -> F:
    """The arithmetic-geometric mean of a and b, for a >= 0 and b >= 0: the common limit of the means and geometric
    means, computed by ten fixed rounds of the iteration (quadratic convergence: exact to float precision for a ratio
    below 1e6); a zero operand gives zero, or NaN with an infinite partner as scipy's, and any negative operand gives
    NaN."""
    first = a
    second = b
    for _ in range(10):
        mean = (first + second) * 0.5
        root = math.sqrt(first * second)
        first = mean
        second = root
    value = math.where((a == 0.0) or (b == 0.0), a * b * 0.0, first)
    return math.where((a >= 0.0) and (b >= 0.0), value, math.nan)
