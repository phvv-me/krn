from ..._internals.forms import RoundedQuotient
from ...types import R
from ._base import operation


@RoundedQuotient
@operation
def sub[X: ℝ](x: X, y: X) -> X:
    """The difference `x - y` in the type of the operands, rounded to the side `rounding` names, as `add` is."""
    return x - y
