from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._is_integer import _is_integer


@operation
def factorialk[F: fp](n: F, k: F) -> F:
    """The multi-factorial n(n - k)(n - 2k)... down to a positive factor, for an integer n and an integer k of at least
    1, as scipy.special.factorialk: a negative n gives zero, n = 0 gives 1, and a non-integer n or k is NaN."""
    value = n * 0.0 + 1.0
    term = n * 1.0
    for _ in range(171):
        value = value * term if term >= 1.0 else value
        term = term - k
    value = n * 0.0 if n < 0.0 else value
    valid = (_is_integer(n) > 0.0) and (_is_integer(k) > 0.0) and (k >= 1.0)
    return math.where(valid, value, math.nan)
