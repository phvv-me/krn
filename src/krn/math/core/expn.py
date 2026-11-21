from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from .exp1 import exp1


@kernel
def _expn_fraction[F: fp](x: F, n: F) -> F:
    """E_n(x) as e**-x over t_0, where t_i = (x + n + 2i) minus (i + 1)(n + i) over t_(i+1) is the continued fraction
    evaluated backward from depth 60; for x above 1, where it converges fast for every order up to 64."""
    t = x + n + 400.0
    for j in range(200):
        i = 199 - j
        t = (x + (n + 2 * i)) - (i + 1) * (n + i) / t
    return math.exp(-x) / t


@kernel
def _expn_recurrence[F: fp](x: F, n: F) -> F:
    """E_n(x) for 0 < x at most 1, from E_1 by E_(k+1) = (e**-x - x E_k) / k, whose error factor x / k never exceeds
    one, so the error does not grow."""
    decay = math.exp(-x)
    value = exp1(x)
    result = math.where(n == 1.0, value, value * 0.0)
    for k in range(1, 64):
        value = (decay - x * value) / k
        result = math.where(n == k + 1, value, result)
    return result


@Binary
@operation
def expn[F: fp](n: F, x: F) -> F:
    """The generalized exponential integral E_n(x) for an integer order n from 0 to 64, given as a float with an
    integer value: e**-x / x for n = 0, E1 for n = 1, 1 / (n - 1) at x = 0 for n at least 2, and NaN for a negative x,
    a non-integer n, or an order above 64 (scipy expn).

    Precise, measured on apple_m4 over a dense grid of float32 pairs (orders 0 to 64, x from 0 to large): 14 ulp,
    the worst at the continued fraction's entry near x = 25.
    """
    # Named steps, not one nested expression: ty's check time grows exponentially with the depth of nested calls of an
    # overloaded function (https://github.com/astral-sh/ty/issues/5041), and four nested `where` calls never finished.
    invalid = (x < 0.0) or (n < 0.0) or (n > 64.0) or (n != math.floor(n))
    tail = math.where(x > 1.0, _expn_fraction(x, n), _expn_recurrence(x, n))
    positive = math.where(n == 0.0, math.exp(-x) / x, tail)
    at_zero = math.where(n < 2.0, math.inf, 1.0 / (n - 1.0))
    return math.where(invalid, math.nan, math.where(x == 0.0, at_zero, positive))
