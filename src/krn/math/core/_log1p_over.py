from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _log1p_over[F: fp](lmbda: F, y: F) -> F:
    """log(1 + lmbda * y) / lmbda: y times log1p(u) / u for the product u = lmbda * y, y itself where u is zero (a
    subnormal product flushes), the fused base where u is at most -1/2, and log|lmbda| + log|y| when u overflows."""
    u = lmbda * y
    return (
        (
            y
            if u == 0.0
            else y * (math.log1p(u) / u)
            if math.isfinite(u)
            else (math.log(math.abs(lmbda)) + math.log(math.abs(y))) / lmbda
        )
        if u > -0.5
        else math.log(math.fma(lmbda, y, 1.0)) / lmbda
    )
