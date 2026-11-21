from ..._internals.forms import RoundedQuotient
from ..._internals.operation import operation
from ...types import R


@RoundedQuotient
@operation
def mul[X: ℝ](x: X, y: X) -> X:
    """The product `x * y` in the type of the operands, rounded to the side `rounding` names.

    `mul(x, y)` is `x * y`. A directed mode composes the product from its exact error where no rounded instruction
    exists; a nonzero result below the smallest normal is not handled yet (directed.py)."""
    return x * y
