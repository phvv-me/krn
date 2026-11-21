from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .gammaln import gammaln


@operation
def multigammaln[F: fp](a: F, d: int) -> F:
    """The multivariate log-gamma function of dimension d: the sum of gammaln(a - j / 2) for j < d, plus d(d - 1) / 4
    times log(pi), for a > (d - 1) / 2 and an integer d of at most 16; any other argument gives NaN."""
    zero = math.copysign(0.0, a)  # a zero of the operand's type that stays zero at an infinite a
    dimension = zero + d  # the dimension as the operand's type
    total = zero
    shift = zero
    index = zero
    for _ in range(16):
        total = total + math.where(index < dimension, gammaln(a - shift), zero)
        shift = shift + 0.5
        index = index + 1.0
    constant = dimension * (dimension - 1.0) * 0.25 * 1.1447298858494002
    return math.where(a > (dimension - 1.0) * 0.5, total + constant, math.nan)
