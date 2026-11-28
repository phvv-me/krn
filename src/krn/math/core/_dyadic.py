from ...types.numbers.rational import frac
from ._base import fp, i32, kernel, math


@kernel
def _dyadic[F: fp, Q: frac](value: F, like: Q) -> Q:
    """`value` as a fraction of the type of `like` on a power-of-two denominator, the cheap way to one."""
    places = i32(like.num.dtype.bits - 2)
    shift = math.max(places - math.max(math.ilogb(value), i32(-1)), i32(0))
    scaled = math.rint(math.ldexp(value, shift))
    full = math.abs(scaled) >= math.ldexp(value.dtype(1.0), places + 1)
    past = i32(1) if full and (shift > 0) else i32(0)
    num = math.ldexp(scaled, -past).to(like.num.dtype)
    size = math.abs(num).to(like.den.dtype)
    drop = math.min(math.bitwise_count((size & (0 - size)) - 1).to(i32), shift - past)
    return like.dtype(num >> drop.to(like.num.dtype), like.den.dtype(1) << (shift - past - drop).to(like.den.dtype))
