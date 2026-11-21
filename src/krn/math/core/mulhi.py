from ... import math
from ..._internals.operation import operation
from ...types.numbers.integer import i32, u32
from .umulhi import umulhi


@operation
def mulhi(x: i32, y: i32) -> i32:
    """The high 32 bits of the signed product of x and y, as CUDA's __mulhi.

    It is the unsigned high part, less y where x is negative and less x where y is negative, all in 32 bits, as
    `mul64hi` is in 64."""
    unsigned_x = x.to(u32)
    unsigned_y = y.to(u32)
    high = umulhi(unsigned_x, unsigned_y)
    high = high - math.where(x < 0, unsigned_y, unsigned_y * 0) - math.where(y < 0, unsigned_x, unsigned_x * 0)
    return high.to(i32)
