"""The combinatorial functions of scipy.special as plain krn code: the binomial and permutation counts, the factorial
and its double and multi-step forms. An integer count is an exact product over fixed 170-step loops, exact in the
operand's type while the products are, and the generalized forms (a real N or k) use the gamma function's log-form.
There is no exact= keyword: the result is in the operand's type, as in every other krn function."""

from krn import math
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.types import f32
from krn.types.numbers.floating import fp


@operation
def _is_integer[F: fp](x: F) -> F:
    return math.where(x == math.floor(x), x * 0.0 + 1.0, x * 0.0)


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


@operation
def factorial[F: fp](n: F) -> F:
    """The factorial n!, as scipy.special.factorial: an integer n of at least 0 is an exact product of its factors (up
    to 170!, beyond which the value is infinite), a negative integer gives zero, and any other n is gamma(n + 1)."""
    value = n * 0.0 + 1.0
    index = n * 0.0
    for _ in range(170):
        value = math.where(index < n, value * (index + 1.0), value)
        index = index + 1.0
    value = math.where(n > 170.0, n * 0.0 + math.inf, value)
    value = math.where(_is_integer(n) > 0.0, value, math.gamma(n + 1.0))
    return math.where(n < 0.0, 0.0, value)  # minus infinity too, where n * 0 would be NaN


@operation
def factorial2[F: fp](n: F) -> F:
    """The double factorial n!! of an integer n: the product of n, n - 2, ... down to 1 or 2, with 0!! and (-1)!! equal
    to 1 and a negative n giving zero, as scipy gives it. A non-integer n is NaN, since scipy refuses it without
    extend="complex", which krn does not offer."""
    value = n * 0.0 + 1.0
    term = n * 1.0
    for _ in range(171):
        value = math.where(term >= 1.0, value * term, value)
        term = term - 2.0
    value = math.where(n < 0.0, n * 0.0, value)
    return math.where(_is_integer(n) > 0.0, value, math.nan)


@operation
def factorialk[F: fp](n: F, k: F) -> F:
    """The multi-factorial n(n - k)(n - 2k)... down to a positive factor, for an integer n and an integer k of at least
    1, as scipy.special.factorialk: a negative n gives zero, n = 0 gives 1, and a non-integer n or k is NaN."""
    value = n * 0.0 + 1.0
    term = n * 1.0
    for _ in range(171):
        value = math.where(term >= 1.0, value * term, value)
        term = term - k
    value = math.where(n < 0.0, n * 0.0, value)
    valid = (_is_integer(n) > 0.0) and (_is_integer(k) > 0.0) and (k >= 1.0)
    return math.where(valid, value, math.nan)


@operation
def stirling2[F: fp](n: F, k: F) -> F:
    """The Stirling number of the second kind S(n, k), the ways to split n items into k nonempty blocks, as
    scipy.special.stirling2 with exact=False: the alternating sum (1/k!) sum_j (-1)**(k - j) C(k, j) j**n, rounded to
    the nearest integer, since the value is one. Zero for a negative argument or k > n, and NaN for a non-integer
    argument. The terms are evaluated through exp and log, and the factorial in a fixed 170-step loop; in float32 the
    factorial overflows above k = 34. Measured against scipy on 0 <= n <= 12, 0 <= k <= 13: exact in float64 on neon,
    and relative 8e-5 in float32 on apple_m4 and neon, where the value near 5e8 is off by one."""
    total = n * 0.0
    binom = n * 0.0 + 1.0
    index = n * 0.0
    sign = math.where(math.floor(k * 0.5) * 2.0 != k, n * 0.0 - 1.0, n * 0.0 + 1.0)
    for _ in range(171):
        power = math.where(index == 0.0, math.where(n == 0.0, n * 0.0 + 1.0, n * 0.0), math.exp(n * math.log(index)))
        total = math.where(index <= k, total + sign * binom * power, total)
        binom = math.where(index < k, binom * (k - index) / (index + 1.0), binom)
        sign = -sign
        index = index + 1.0
    factorial = n * 0.0 + 1.0
    count = n * 0.0 + 1.0
    for _ in range(170):
        factorial = math.where(count <= k, factorial * count, factorial)
        count = count + 1.0
    value = math.rint(total / factorial)
    integers = (_is_integer(n) > 0.0) and (_is_integer(k) > 0.0)
    zero = (n < 0.0) or (k < 0.0) or (k > n)
    return math.where(integers, math.where(zero, n * 0.0, value), math.nan)


@specialize(stirling2, Target, operands=frozenset({F16}))
def _stirling2_half[F: fp](n: F, k: F) -> F:
    """Half precision computed in float32 and rounded once: the sum is exact there, and a half rounds its terms."""
    return stirling2(n.to(f32), k.to(f32)).to(n.dtype)
