from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._exprel import _exprel


@kernel
def _box_transform[F: fp](log_x: F, lmbda: F) -> F:
    """(e**(lmbda * log_x) - 1) / lmbda for a nonzero lmbda of magnitude at least 1e-19: log_x times exprel of the
    product while that product is at most 88, the exact e**product / lmbda beyond it, and expm1 of the product over
    lmbda when log_x is infinite."""
    product = lmbda * log_x
    return math.where(
        math.isfinite(log_x) and math.isfinite(product),
        math.where(
            product > 88.0,
            math.copysign(math.exp(product - math.log(math.abs(lmbda))), lmbda),
            log_x * _exprel(product),
        ),
        math.expm1(product) / lmbda,
    )
