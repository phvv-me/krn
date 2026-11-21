"""NumPy's elementwise names that krn.math lacked: the sign, the sign-bit and infinity predicates, the NaN-aware
log-sum-exp pair, heaviside, the angle conversions and float_power. Each is composed from the krn.math functions it
names; the functions take float operands except where an integer form is stated."""

from ..._internals.forms import Folded
from ..._internals.operation import operation
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types import R
from ...types.numbers.integer import Integer, u1


@Folded
@operation
def sign[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """-1, 0 or 1 with the sign of x; a NaN passes through, and a signed zero gives that zero. Integers take the same
    three values in their own type."""
    return 1 if x > 0 else -1 if x < 0 else x


@sign.specialize
def _[I: Integer](x: I):
    """-1, 0 or 1 of an integer in its own type: the difference of 2 flags.

    It writes no literal, so it holds for a type with no 1, as `i1` is, and for one with no -1, as an unsigned
    one is. Every other function that needs the sign of an integer calls this one."""
    return u1(x > 0).to(x.dtype) - u1(x < 0).to(x.dtype)
