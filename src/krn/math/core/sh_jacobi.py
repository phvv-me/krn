from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._jacobi import _jacobi
from ._zero_like import _zero_like
from .gammaln import gammaln


@operation
def sh_jacobi[F: fp](n: i32 | int, p: F, q: F, x: F) -> F:
    """The shifted Jacobi polynomial G_n(p, q, x) = P_n^(p - q, q - 1)(2x - 1) / binom(2n + p - 1, n), scipy's
    normalization, for p > 0; scipy's eval_sh_jacobi(n, p, q, x). The factor is exp of gammaln differences."""
    degree = _zero_like(x)
    for _ in range(n):
        degree = degree + 1.0
    scale = math.exp(gammaln(degree + 1.0) + gammaln(degree + p) - gammaln(2.0 * degree + p))
    return scale * _jacobi(n, p - q, q - 1.0, 2.0 * x - 1.0)
