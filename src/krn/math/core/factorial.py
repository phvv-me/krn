from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._is_integer import _is_integer


@operation
def factorial[F: fp](n: F) -> F:
    """The factorial n!, as scipy.special.factorial: an integer n of at least 0 is an exact product of its factors (up
    to 170!, beyond which the value is infinite), a negative integer gives zero, and any other n is gamma(n + 1)."""
    value = n * 0.0 + 1.0
    index = n * 0.0
    for _ in range(170):
        value = value * (index + 1.0) if index < n else value
        index = index + 1.0
    value = n * 0.0 + math.inf if n > 170.0 else value
    value = value if _is_integer(n) > 0.0 else math.gamma(n + 1.0)
    return math.where(n < 0.0, 0.0, value)
