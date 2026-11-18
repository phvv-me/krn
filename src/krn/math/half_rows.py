"""The row of `nextafter` for a half precision operand, which walks the grid of the operand's own type.

The grid of `f16` or `bf16` is walked through the value's bits, an integer that counts the floats of one sign upward,
so the step never leaves the 16 bits of the value. `krn.math` registers the row for the half precision types.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp
from ..types.numbers.integer import u16


@kernel
def _above[H: fp](x: H) -> H:
    """The half precision value next above a finite x or minus infinity.

    Zero of either sign steps to the smallest subnormal. The sign and the size are read from the bits, so a target
    that compares a subnormal as zero still steps from it."""
    bits = math.bitcast(x, u16)
    size = bits & 0x7FFF
    positive = math.where(size == 0, 0x0001, bits + 1)
    return math.bitcast(math.where(bits == size, positive, math.where(size == 0, 0x0001, bits - 1)), x.dtype)


@kernel
def _below[H: fp](x: H) -> H:
    """The half precision value next below a finite x or plus infinity.

    Zero of either sign steps to the negative smallest subnormal, read from the bits as `_above` reads it."""
    bits = math.bitcast(x, u16)
    size = bits & 0x7FFF
    negative = math.where(size == 0, 0x8001, bits + 1)
    return math.bitcast(math.where(bits == size, math.where(size == 0, 0x8001, bits - 1), negative), x.dtype)


def following[H: fp](x: H, y: H) -> H:
    """The next value of the operand's type after x toward y.

    It is y where the two are equal, and a NaN where either is one."""
    step = _above(x) if y > x else _below(x)
    return x + y if x != x or y != y else y if x == y else step
