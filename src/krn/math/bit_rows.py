from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp
from ..types.numbers.integer import i32, u1, u16


@kernel
def binary_exponent[F: fp](x: F) -> i32:
    """Read the unbiased FP32 exponent, including the leading bit of a subnormal."""
    bits = math.bitcast(x, i32) & 0x7FFFFFFF
    field = bits >> 23
    if bits == 0:
        return i32(-2147483647) - 1
    if field == 255:
        return i32(2147483647)
    if field == 0:
        return -118 - math.clz(bits).to(i32)
    return field - 127


@kernel
def signed_as[H: fp](x: H, y: H) -> H:
    """x with the sign of y, a NaN's sign included: the size bits of one and the sign bit of the other."""
    return math.bitcast((math.bitcast(x, u16) & 0x7FFF) | (math.bitcast(y, u16) & 0x8000), x.dtype)


@kernel
def negative_bit[H: fp](x: H) -> u1:
    """Whether the sign bit of x is set, which a negative zero and a negative NaN have too."""
    return u1((math.bitcast(x, u16) >> 15) != 0)


@kernel
def toward_zero[H: fp](x: H) -> H:
    """x without its fraction, with the sign of x, so a value in (-1, 0) is a negative zero."""
    bits = math.bitcast(x, u16)
    unit = int(1.0 / x.dtype.eps)
    bias = 16384 // unit - 1
    exponent = (bits & 0x7FFF) // unit
    below = exponent < bias
    places = math.min(exponent * 0 if below else exponent - bias, exponent * 0 + 15)
    step = (exponent * 0 + unit) >> places
    kept = bits if step == 0 else bits & ~(step - 1)
    return math.bitcast(bits & 0x8000 if below else kept, x.dtype)


@kernel
def split[H: fp](x: H) -> tuple[H, H]:
    """The fraction and the whole part of x, each with the sign of x, as C's modf: an infinity has a zero fraction
    and a NaN is a NaN twice. It is the row of `modf` that names the half types, built from the rows here."""
    whole = toward_zero(x)
    endless = (x == x) and (x - x != 0.0)
    return signed_as(math.where(endless, 0.0, x - whole), x), whole


@kernel
def downward[H: fp](x: H) -> H:
    """The largest whole number that is not above x."""
    whole = toward_zero(x)
    return whole - 1.0 if whole > x else whole


@kernel
def upward[H: fp](x: H) -> H:
    """The smallest whole number that is not below x."""
    whole = toward_zero(x)
    return whole + 1.0 if whole < x else whole


@kernel
def parted[H: fp](x: H) -> tuple[H, i32]:
    """The mantissa and the exponent of x, as (m, e) with x = m * 2**e and 0.5 <= |m| < 1, as C's frexp: a zero, an
    infinity and a NaN are themselves with exponent 0."""
    bits = math.bitcast(x, u16)
    unit = int(1.0 / x.dtype.eps)
    bias = 16384 // unit - 1
    size = bits & 0x7FFF
    field = size // unit
    fraction = size & (unit - 1)
    shift = math.clz(size * 0 + 1 if fraction == 0 else fraction) - math.clz(size * 0 + unit)
    moved = (fraction << (shift if field == 0 else shift * 0)) & (unit - 1)
    lost = shift.to(i32) - 1 if field == 0 else shift.to(i32) * 0
    held = size == 0 or field == 32768 // unit - 1
    mantissa = (bits & 0x8000) | ((bias - 1) * unit) | moved
    exponent = field.to(i32) - bias + 1 - lost
    return math.bitcast(bits if held else mantissa, x.dtype), exponent * 0 if held else exponent


@kernel
def scaled[H: fp](x: H, exponent: i32) -> H:
    """x * 2**exponent, rounded once to the type of x, as C's ldexp: the exponent field takes the sum where the result
    is normal, an overflow is an infinity of the sign of x, and a subnormal result drops its low bits with one
    rounding to nearest, ties to even, on the integer of the significand."""
    bits = math.bitcast(x, u16)
    unit = int(1.0 / x.dtype.eps)
    top = 32768 // unit - 1
    mantissa, own = parted(x)
    low = math.bitcast(mantissa, u16)
    field = own + math.max(math.min(exponent, exponent * 0 + 65536), exponent * 0 - 65536) + (16384 // unit - 2)
    significand = (low & (unit - 1)) | unit
    places = math.max(math.min(1 - field, field * 0 + 15), field * 0 + 1).to(u16)
    kept = significand >> places
    rest = significand & ((places * 0 + 1 << places) - 1)
    half = places * 0 + 1 << (places - 1)
    rounded = kept + (kept * 0 + 1 if rest > half or (rest == half and (kept & 1) == 1) else kept * 0)
    normal = (field.to(u16) * unit) | (low & (unit - 1))
    sized = low * 0 + top * unit if field >= top else rounded if field < 1 else normal
    held = (bits & 0x7FFF) == 0 or (bits & 0x7FFF) // unit == top
    return math.bitcast(bits if held else (bits & 0x8000) | sized, x.dtype)
