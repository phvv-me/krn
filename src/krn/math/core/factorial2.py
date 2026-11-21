from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._is_integer import _is_integer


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
