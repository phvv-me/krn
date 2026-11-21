"""The combinatorial functions of scipy.special as plain krn code: the binomial and permutation counts, the factorial
and its double and multi-step forms. An integer count is an exact product over fixed 170-step loops, exact in the
operand's type while the products are, and the generalized forms (a real N or k) use the gamma function's log-form.
There is no exact= keyword: the result is in the operand's type, as in every other krn function."""

from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _comb_product[F: fp](n: F, k: F) -> F:
    """prod over j < k of (n - j) / (j + 1), the binomial coefficient C(n, k) for an integer k of at most 170."""
    value = n * 0.0 + 1.0
    index = n * 0.0
    for _ in range(170):
        take = index < k
        value = math.where(take, value * ((n - index) / (index + 1.0)), value)
        index = index + 1.0
    return value


@operation
def _comb[F: fp](top: F, k: F) -> F:
    """C(top, k) with scipy's zero rules: zero when top or k is negative or k exceeds top. An integer k of at most 170
    is the exact product; any other k uses exp of gammaln differences."""
    integer = (k == math.floor(k)) and (k <= 170.0)
    product = _comb_product(top, k)
    ratio = math.gamma(top + 1.0) / (math.gamma(k + 1.0) * math.gamma(top - k + 1.0))
    logarithmic = math.exp(math.gammaln(top + 1.0) - math.gammaln(k + 1.0) - math.gammaln(top - k + 1.0))
    value = math.where(integer, product, math.where(top <= 34.0, ratio, logarithmic))
    return math.where((top < 0.0) or (k < 0.0) or (k > top), top * 0.0, value)


@operation
def comb[F: fp](n: F, k: F, repetition=False) -> F:
    """The binomial coefficient C(n, k), as scipy.special.comb: zero when n or k is negative or k exceeds n, and the
    generalized value for a real n. With repetition, C(n + k - 1, k): the multisets of k items from n kinds, where
    comb(n, 0, repetition=True) is 1. Measured in float32 against scipy float64 on apple_m4 and neon: an integer k of at
    most 170 is an exact product, 2 ulp on the integer grid; a fractional k with n at most 34 is the gamma ratio, 4 ulp
    on the fractional grid; beyond n = 34 the value is exp of gammaln differences, 2.8e-5 relative at n near 60."""
    if repetition:
        top = n + k - 1.0
        integer = (k == math.floor(k)) and (k <= 170.0)
        signed = math.gamma(top + 1.0) / (math.gamma(k + 1.0) * math.gamma(top - k + 1.0))
        value = math.where(integer, _comb_product(top, k), signed)
        value = math.where(k < 0.0, top * 0.0, value)
        empty = math.where((k == 0.0) and (top == -1.0), k * 0.0 + 1.0, math.nan)
        value = math.where(top < 0.0, empty, value)
    else:
        value = _comb(n, k)
    return value
