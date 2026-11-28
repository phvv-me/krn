from ..._internals.forms import RoundedQuotient
from ...types import R
from ._base import operation


@RoundedQuotient
@operation
def mul[X: ℝ](x: X, y: X) -> X:
    """The product `x * y` in the type of the operands, rounded to the side `rounding` names."""
    return x * y
