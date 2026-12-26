from ..._internals.forms import Folded
from ...types import R
from ...types.numbers.integer import u1
from ._base import Integer, Tensor, Tile, operation


@Folded
@operation
def sign[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """-1, 0 or 1 with the sign of x; a NaN passes through, and a signed zero gives that zero. Integers take the same
    three values in their own type."""
    return 1 if x > 0 else -1 if x < 0 else x


@sign.on
def _[I: Integer](x: I):
    """-1, 0 or 1 of an integer in its own type: the difference of 2 flags."""
    return u1(x > 0).to(x.dtype) - u1(x < 0).to(x.dtype)


@sign.on
def _(x: u1):
    """A flag is never negative, so it is its own sign."""
    return x
