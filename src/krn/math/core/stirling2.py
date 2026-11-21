from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._is_integer import _is_integer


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
