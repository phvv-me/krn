from ..._internals.forms import RoundedQuotient
from ..._internals.operation import operation
from ...types import R


@RoundedQuotient
@operation
def add[X: ℝ](x: X, y: X) -> X:
    """The sum `x + y` in the type of the operands, rounded to the side `rounding` names.

    `add(x, y)` is `x + y`. With `T.rd`, `T.ru` or `T.rz` a float sum that is inexact goes down, up or toward zero:
    NVIDIA prints its rounded instruction for `f32`, and every other float type and target composes the sum from its
    exact error. An exact zero sum is -0 toward minus infinity unless both operands are +0."""
    return x + y
