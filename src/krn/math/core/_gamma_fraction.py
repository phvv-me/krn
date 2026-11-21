from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._gamma_prefactor import _gamma_prefactor


@operation
def _gamma_fraction[F: fp](a: F, x: F) -> F:
    """The upper regularized gamma function by its continued fraction for x at or above a + 1, evaluated backward from a
    fixed depth of 60: the tail is a truncation, and the backward pass damps the rounding that the forward (modified
    Lentz) pass would accumulate over every term."""
    tail = x + 121.0 - a  # the innermost denominator x + 1 - a + 2 * 60
    index = a * 0.0 + 60.0
    for _ in range(60):
        numerator = -index * (index - a)
        tail = x + 2.0 * index - 1.0 - a + numerator / tail
        index = index - 1.0
    return _gamma_prefactor(a, x) / tail
