from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _perm_product[F: fp](n: F, k: F) -> F:
    """prod over j < k of (n - j), the permutation count N!/(N - k)! for an integer k of at most 170."""
    value = n * 0.0 + 1.0
    index = n * 0.0
    for _ in range(170):
        take = index < k
        value = math.where(take, value * (n - index), value)
        index = index + 1.0
    return value


@operation
def perm[F: fp](n: F, k: F) -> F:
    """The permutation count N!/(N - k)!, as scipy.special.perm: zero when n or k is negative or k exceeds n, and the
    generalized value for a real n or k. Measured in float32 against scipy float64: an integer k of at most 170 is an
    exact product, 2 ulp on the integer grid; a fractional k with n at most 34 is the gamma ratio, 4 ulp on the
    fractional grid; beyond n = 34 the value is exp of gammaln differences."""
    integer = (k == math.floor(k)) and (k <= 170.0)
    product = _perm_product(n, k)
    ratio = math.gamma(n + 1.0) / math.gamma(n - k + 1.0)
    logarithmic = math.exp(math.gammaln(n + 1.0) - math.gammaln(n - k + 1.0))
    value = math.where(integer, product, math.where(n <= 34.0, ratio, logarithmic))
    return math.where((n < 0.0) or (k < 0.0) or (k > n), n * 0.0, value)
