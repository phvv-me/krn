"""The integer intrinsics of CUDA's families, as plain krn code over shifts, masks and widening conversions: halving
adds, the low and high halves of products, and the sums of byte absolute differences. Each lowers wherever those do.
The unsigned forms carry a `u` prefix, as CUDA names them: `umulhi` is the unsigned high product Philox needs."""

from .. import math
from .._internals.operation import operation
from ..types.numbers.integer import Integer, i32, i64, u16, u32, u64


@operation
def bitwise_count[S: Integer](x: S) -> u32:
    """The number of 1 bits of |x|, as NumPy's bitwise_count: a negative value counts as its magnitude does (-15
    has 4), where `popc` counts the bits of the two's complement pattern, as CUDA's __popc does (5 in 8 bits)."""
    return math.popc(math.abs(x))


@operation
def hadd(x: i32, y: i32) -> i32:
    """The average of x and y rounded down, without overflow: (x & y) + ((x ^ y) >> 1), as CUDA's __hadd."""
    return (x & y) + ((x ^ y) >> 1)


@operation
def uhadd(x: u32, y: u32) -> u32:
    """The unsigned average of x and y rounded down, without overflow, as CUDA's __uhadd."""
    return (x & y) + ((x ^ y) >> 1)


@operation
def mul24(x: i32, y: i32) -> i32:
    """The low 32 bits of the product of the signed low 24 bits of x and of y, as CUDA's __mul24."""
    return ((x << 8) >> 8) * ((y << 8) >> 8)


@operation
def umul24(x: u32, y: u32) -> u32:
    """The low 32 bits of the product of the low 24 bits of x and of y, as CUDA's __umul24."""
    return (x & 0xFFFFFF) * (y & 0xFFFFFF)


@operation
def mulhi(x: i32, y: i32) -> i32:
    """The high 32 bits of the signed product of x and y, as CUDA's __mulhi.

    The product is written in 64 bits because that is how a compiler is told to emit the multiply-high
    instruction of the machine: the result is the same integer for every pair, so nothing is gained or lost in a
    wider type, and 4 products of 16-bit halves would compute it several times slower."""
    return ((x.to(i64) * y.to(i64)) >> 32).to(i32)


@operation
def umulhi(x: u32, y: u32) -> u32:
    """The high 32 bits of the unsigned product of x and y, as CUDA's __umulhi, written as `mulhi` is."""
    return ((x.to(u64) * y.to(u64)) >> 32).to(u32)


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


@operation
def mul64hi[S: i64](x: S, y: S) -> S:
    """The high 64 bits of the signed 128-bit product of x and y, as CUDA's __mul64hi: the unsigned high part, less y
    where x is negative and less x where y is negative."""
    unsigned_x = x.to(u64)
    unsigned_y = y.to(u64)
    high = umul64hi(unsigned_x, unsigned_y)
    high = high - math.where(x < 0, unsigned_y, unsigned_y * 0) - math.where(y < 0, unsigned_x, unsigned_x * 0)
    return high.to(x.dtype)


@operation
def _absolute_difference[S: Integer](x: S, y: S) -> S:
    return math.where(x > y, x - y, y - x)


@operation
def sad(x: i32, y: i32, z: u32) -> u32:
    """|x - y| + z modulo 2**32, the sum of an absolute difference of two signed integers and an unsigned one, as
    CUDA's __sad. The difference is formed in u32, which holds the distance of any 2 values of i32."""
    return math.where(x > y, x.to(u32) - y.to(u32), y.to(u32) - x.to(u32)) + z


@operation
def usad(x: u32, y: u32, z: u32) -> u32:
    """|x - y| + z modulo 2**32 for unsigned integers, as CUDA's __usad."""
    return math.where(x > y, x - y, y - x) + z


@operation
def bswap16(x: u16) -> u16:
    """The two bytes of x in the other order."""
    return (x << 8) | (x >> 8)


@operation
def bswap32(x: u32) -> u32:
    """The four bytes of x in the other order."""
    return (x << 24) | ((x & 0xFF00) << 8) | ((x >> 8) & 0xFF00) | (x >> 24)


@operation
def bswap64(x: u64) -> u64:
    """The eight bytes of x in the other order: the two halves swapped, each with its bytes reversed."""
    low = bswap32((x & 0xFFFFFFFF).to(u32)).to(u64)
    high = bswap32((x >> 32).to(u32)).to(u64)
    return (low << 32) | high


@operation
def fns(mask: u32, base: u32, offset: i32) -> u32:
    """The position of the n-th set bit of `mask` counted from bit `base`, as CUDA's __fns: upward for a positive
    `offset` and downward for a negative one, with the bit at `base` counted first. A zero `offset` gives `base`
    when its bit is set. No such bit gives 0xFFFFFFFF. `base` is read modulo 32."""
    start = (base & 31).to(i32)
    step = math.where(offset < 0, -1, 1)
    wanted = math.where(offset < 0, -offset, offset) - 1
    found = u32(0xFFFFFFFF)
    position = start
    count = wanted
    for _ in range(32):
        inside = position >= 0 and position < 32
        probe = math.where(inside, position, 0).to(u32)
        hit = inside and ((mask >> probe) & 1) == 1 and found == 0xFFFFFFFF
        found = math.where(hit and count == 0, probe, found)
        count = math.where(hit, count - 1, count)
        position = position + step
    at_base = math.where(((mask >> start.to(u32)) & 1) == 1, start.to(u32), u32(0xFFFFFFFF))
    return math.where(offset == 0, at_base, found)


@operation
def vsadu(a: u32, b: u32, c: u32) -> u32:
    """The sum of the absolute differences of the four bytes of a and b, plus c, modulo 2**32, as CUDA's __vsadu4."""
    return (
        c
        + _absolute_difference(a & 255, b & 255)
        + _absolute_difference((a >> 8) & 255, (b >> 8) & 255)
        + _absolute_difference((a >> 16) & 255, (b >> 16) & 255)
        + _absolute_difference(a >> 24, b >> 24)
    )


@operation
def vsads(a: i32, b: i32, c: i32) -> i32:
    """The sum of the absolute differences of the four signed bytes of a and b, plus c, modulo 2**32, as CUDA's
    __vsads4."""
    return (
        c
        + _absolute_difference((a << 24) >> 24, (b << 24) >> 24)
        + _absolute_difference((a << 16) >> 24, (b << 16) >> 24)
        + _absolute_difference((a << 8) >> 24, (b << 8) >> 24)
        + _absolute_difference(a >> 24, b >> 24)
    )
