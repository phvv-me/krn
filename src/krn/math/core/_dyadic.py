from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ...types.numbers.integer import i32
from ...types.numbers.rational import frac


@kernel
def _dyadic[F: fp, Q: frac](value: F, like: Q) -> Q:
    """`value` as a fraction of the type of `like` on a power-of-two denominator, the cheap way to one.

    The denominator is the largest power of two that keeps the numerator, `value` times it rounded once, inside its
    type: a value below 1 keeps all the bits of a part but one, and a larger one loses one more for each binary
    place before its point. A numerator that rounds up to the next power of two takes half the denominator. The
    fraction is in lowest terms by a shift, the count of the numerator's low zero bits, with no divisor search. It
    is the float's value to that many bits, not the nearest fraction of the type, which a search of denominators
    would find (owner, 2026-11-20: the cheap one now, the true one later). A value past the type's numerators
    raises OverflowError, and a NaN raises as its conversion to an integer does."""
    places = i32(like.num.dtype.bits - 2)
    shift = math.max(places - math.max(math.ilogb(value), i32(-1)), i32(0))
    scaled = math.rint(math.ldexp(value, shift))
    full = math.abs(scaled) >= math.ldexp(value.dtype(1.0), places + 1)
    past = math.where(full and (shift > 0), i32(1), i32(0))
    num = math.ldexp(scaled, -past).to(like.num.dtype)
    size = math.abs(num).to(like.den.dtype)
    drop = math.min(math.bitwise_count((size & (0 - size)) - 1).to(i32), shift - past)
    return like.dtype(num >> drop.to(like.num.dtype), like.den.dtype(1) << (shift - past - drop).to(like.den.dtype))
