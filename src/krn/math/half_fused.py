from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp
from ..types.numbers.integer import i32, u1, u16, u64
from .half_directed import _is_finite, _parts


@kernel
def _lifted(significand: u64, exponent: i32) -> tuple[u64, i32]:
    """A significand shifted until its first bit is bit 61, and the exponent of its unit after the shift.

    A zero stays zero and takes an exponent below every other, so it is never the term the other is moved to."""
    shift = math.clz(significand * 0 + 1 if significand == 0 else significand).to(i32) - 2
    return significand << shift.to(u64), exponent * 0 - 100000 if significand == 0 else exponent - shift


@kernel
def _lowered(value: u64, places: i32) -> u64:
    """`value` shifted right by `places`, 63 at most, with every bit it loses kept as one sticky bit in bit 0."""
    count = math.min(math.max(places, places * 0), places * 0 + 63).to(u64)
    lost = (value & ((value * 0 + 1 << count) - 1)) != 0
    return (value >> count) | (value * 0 + 1 if lost else value * 0)


@kernel
def _terms[H: fp](a: H, b: H, c: H) -> tuple[u64, u64, i32, u1]:
    """The sizes of a * b and of c as integers of one unit, the term of the larger power of two first, the exponent
    of that unit, and whether the product is the first.

    The first is exact; the second holds a sticky bit where it was moved down past its last bit."""
    unit = int(1.0 / a.dtype.eps)
    span = 16384 // unit - 1 + (10 if unit == 1024 else 7)
    first, high = _parts(a)
    second, low = _parts(b)
    third, own = _parts(c)
    product, raised = _lifted((first * second).to(u64), high + low - 2 * span)
    addend, held = _lifted(third.to(u64), own - span)
    ahead = raised >= held
    moved = _lowered(addend if ahead else product, raised - held if ahead else held - raised)
    return product if ahead else addend, moved, raised if ahead else held, u1(ahead)


@kernel
def _total[H: fp](a: H, b: H, c: H) -> tuple[u64, i32, u1]:
    """The size of the exact a * b + c as an integer, the exponent of its unit, and whether the value is negative.

    2 terms of one sign add; of 2 signs the smaller is taken from the larger, whose sign the result has."""
    top, moved, exponent, ahead = _terms(a, b, c)
    crossed = (math.bitcast(a, u16) ^ math.bitcast(b, u16)) >= 0x8000
    under = math.bitcast(c, u16) >= 0x8000
    leading = (ahead and crossed) or (not ahead and under)
    turned = crossed != under and top < moved
    size = top + moved if crossed == under else top - moved if top >= moved else moved - top
    return size, exponent, u1((leading and not turned) or (turned and not leading))


@kernel
def _cut(size: u64, drop: i32) -> tuple[u64, i32]:
    """The bits of `size` above its lowest `drop`, and what the dropped ones are: 0 for nothing, 1 for less than half
    of the last place kept, 2 for the half, 3 for more. A drop of 64 bits or more keeps nothing of a nonzero size
    and is less than the half."""
    count = math.min(drop, drop * 0 + 63).to(u64)
    rest = size & ((size * 0 + 1 << count) - 1)
    half = size * 0 + 1 << (count - 1)
    one = drop * 0 + 1
    state = one * 0 if rest == 0 else one if rest < half else one * 2 if rest == half else one * 3
    return size * 0 if drop > 63 else size >> count, one if drop > 63 else state


@kernel
def _placed[H: fp](like: H, size: u64, exponent: i32, outward: u1, nearest: u1) -> u16:
    """The bits of the nonzero size `size * 2**exponent` rounded once to the type of `like`, without a sign.

    `nearest` rounds to nearest with ties to even; otherwise `outward` rounds away from zero and its absence toward
    it. The exponent field counts down to 1 and a smaller result drops the bits a subnormal has no place for; a
    carry out of the significand moves into the field by the addition itself."""
    unit = int(1.0 / like.dtype.eps)
    first = 63 - math.clz(size).to(i32)
    field = exponent + first + (16384 // unit - 1)
    kept, state = _cut(size, first - (10 if unit == 1024 else 7) + math.max(1 - field, field * 0))
    even = state == 3 or (state == 2 and (kept & 1) == 1)
    grown = (nearest and even) or (not nearest and outward and state != 0)
    bits = (math.max(field, field * 0 + 1) - 1).to(u64) * unit + kept + (kept * 0 + 1 if grown else kept * 0)
    top = bits * 0 + (32768 // unit - 1) * unit
    return ((top if nearest or outward else top - 1) if bits >= top else bits).to(u16)


@kernel
def _fused[H: fp](a: H, b: H, c: H, mode: i32) -> H:
    """a * b + c rounded once by `mode`: 0 to nearest, 1 toward minus infinity, 2 toward plus infinity, 3 toward zero.

    An exact zero is -0 where both terms are negative, and where they differ under mode 1; otherwise +0. An operand
    that is not finite gives what IEEE 754 does: c where the product is finite, else the product plus c."""
    size, exponent, negative = _total(a, b, c)
    crossed = (math.bitcast(a, u16) ^ math.bitcast(b, u16)) >= 0x8000
    under = math.bitcast(c, u16) >= 0x8000
    outward = (mode == 1 and negative) or (mode == 2 and not negative)
    bits = _placed(a, size * 0 + 1 if size == 0 else size, exponent, u1(outward), u1(mode == 0))
    signed = bits | 0x8000 if negative else bits
    zero = bits * 0 + 0x8000 if (crossed and under) or (mode == 1 and crossed != under) else bits * 0
    special = c if _is_finite(a) and _is_finite(b) else a * b + c
    finite = _is_finite(a) and _is_finite(b) and _is_finite(c)
    return math.bitcast(zero if size == 0 else signed, a.dtype) if finite else special


@kernel
def fused[H: fp](a: H, b: H, c: H) -> H:
    """a * b + c with one rounding to nearest, ties to even."""
    return _fused(a, b, c, i32(0))


@kernel
def fused_down[H: fp](a: H, b: H, c: H) -> H:
    """a * b + c with one rounding toward minus infinity."""
    return _fused(a, b, c, i32(1))


@kernel
def fused_up[H: fp](a: H, b: H, c: H) -> H:
    """a * b + c with one rounding toward plus infinity."""
    return _fused(a, b, c, i32(2))


@kernel
def fused_inward[H: fp](a: H, b: H, c: H) -> H:
    """a * b + c with one rounding toward zero."""
    return _fused(a, b, c, i32(3))
