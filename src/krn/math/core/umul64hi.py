from ...compiler.dtypes import U64
from ._base import NV, Apple, native, operation, u64


@native(Apple, air={(U64, U64): "air.mul_hi.u.i64"})
@native(NV, nvvm={(U64, U64): "__nv_umul64hi"})
@operation
def umul64hi[U: u64](x: U, y: U) -> U:
    """The high 64 bits of the unsigned 128-bit product of x and y, as CUDA's __umul64hi, from 32-bit halves. Each
    partial product fits in 64 bits, and the middle sum is below 3 * 2**32."""
    x0 = x & 4294967295
    x1 = x >> 32
    y0 = y & 4294967295
    y1 = y >> 32
    p00 = x0 * y0
    p01 = x0 * y1
    p10 = x1 * y0
    p11 = x1 * y1
    middle = (p00 >> 32) + (p01 & 4294967295) + (p10 & 4294967295)
    return p11 + (p01 >> 32) + (p10 >> 32) + (middle >> 32)
