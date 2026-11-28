from ..._internals.operation import operation
from ...types.numbers.integer import i64, u64
from .umul64hi import umul64hi


@operation
def mul64hi[S: i64](x: S, y: S) -> S:
    """The high 64 bits of the signed 128-bit product of x and y, as CUDA's __mul64hi: the unsigned high part, less y
    where x is negative and less x where y is negative."""
    unsigned_x = x.to(u64)
    unsigned_y = y.to(u64)
    high = umul64hi(unsigned_x, unsigned_y)
    high = high - (unsigned_y if x < 0 else unsigned_y * 0) - (unsigned_x if y < 0 else unsigned_x * 0)
    return high.to(x.dtype)
