from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._gamma_prefactor import _gamma_prefactor


@operation
def _gamma_series[F: fp](a: F, x: F) -> F:
    """The lower regularized gamma function by its power series, for x below a + 1, with a fixed count of 200 terms: the
    terms fall below float64 rounding after about 100 steps at a = 100 and 150 at a = 200."""
    term = 1.0 / a
    total = term
    count = a * 0.0 + 1.0  # the counter as a float of the operand's type
    for _ in range(200):
        term = term * x / (a + count)
        total = total + term
        count = count + 1.0
    return _gamma_prefactor(a, x) * total
