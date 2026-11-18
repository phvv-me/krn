"""Forms of the basic float functions on the bits of a half precision value, for a device with no instruction for them.

`f16` and `bf16` both hold their sign in bit 15 of a 16-bit word, so the sign functions are one mask for the 2 types.
A whole-number rounding clears the bits of the fraction that lie below the place of one, which the exponent field
gives, so it never leaves the 16 bits of the value: nothing here is computed in a wider type. Each row is exact. A
row reads the bits of a scalar or of an element of a tensor; a tile keeps the refusal of its function.

`krn.math` registers each row for the half types on the targets whose own row refuses them (`_register_bit_halves`).
"""

from .. import math
from ..frontend.kernel import kernel
from ..types import info
from ..types.numbers.floating import fp
from ..types.numbers.integer import i32, u1, u16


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
    unit = int(1.0 / info(x.dtype).eps)  # 2**digits, the place of the exponent field: 1024 in f16, 128 in bf16
    bias = 16384 // unit - 1  # the exponent field of one
    exponent = (bits & 0x7FFF) // unit
    below = exponent < bias  # a size under one keeps its sign alone
    places = math.min(math.where(below, exponent * 0, exponent - bias), exponent * 0 + 15)
    step = (exponent * 0 + unit) >> places  # the place of the last whole bit, zero where every bit is whole
    kept = math.where(step == 0, bits, bits & ~(step - 1))
    return math.bitcast(math.where(below, bits & 0x8000, kept), x.dtype)


@kernel
def split[H: fp](x: H) -> tuple[H, H]:
    """The fraction and the whole part of x, each with the sign of x, as C's modf: an infinity has a zero fraction
    and a NaN is a NaN twice. The general body of `modf` in a half type makes LLVM's x86 back end abort on an
    assertion (SelectionDAG.cpp:7844, llvmlite of 2026-11), so the half form is built from the rows here."""
    whole = toward_zero(x)
    endless = (x == x) and (x - x != 0.0)
    return signed_as(math.where(endless, 0.0, x - whole), x), whole


@kernel
def downward[H: fp](x: H) -> H:
    """The largest whole number that is not above x."""
    whole = toward_zero(x)
    return math.where(whole > x, whole - 1.0, whole)


@kernel
def upward[H: fp](x: H) -> H:
    """The smallest whole number that is not below x."""
    whole = toward_zero(x)
    return math.where(whole < x, whole + 1.0, whole)


@kernel
def parted[H: fp](x: H) -> tuple[H, i32]:
    """The mantissa and the exponent of x, as (m, e) with x = m * 2**e and 0.5 <= |m| < 1, as C's frexp: a zero, an
    infinity and a NaN are themselves with exponent 0. A subnormal x is shifted until its first bit is the hidden one,
    by the count of its leading zeros, so every finite value is split exactly."""
    bits = math.bitcast(x, u16)
    unit = int(1.0 / info(x.dtype).eps)
    bias = 16384 // unit - 1
    size = bits & 0x7FFF
    field = size // unit
    fraction = size & (unit - 1)
    shift = math.clz(math.where(fraction == 0, size * 0 + 1, fraction)) - math.clz(size * 0 + unit)
    moved = (fraction << math.where(field == 0, shift, shift * 0)) & (unit - 1)
    lost = math.where(field == 0, shift.to(i32) - 1, shift.to(i32) * 0)  # a subnormal counts from the field of 1
    held = size == 0 or field == 32768 // unit - 1  # a zero, an infinity or a NaN
    mantissa = (bits & 0x8000) | ((bias - 1) * unit) | moved
    exponent = field.to(i32) - bias + 1 - lost
    return math.bitcast(math.where(held, bits, mantissa), x.dtype), math.where(held, exponent * 0, exponent)


@kernel
def scaled[H: fp](x: H, exponent: i32) -> H:
    """x * 2**exponent, rounded once to the type of x, as C's ldexp: the exponent field takes the sum where the result
    is normal, an overflow is an infinity of the sign of x, and a subnormal result drops its low bits with one
    rounding to nearest, ties to even, on the integer of the significand."""
    bits = math.bitcast(x, u16)
    unit = int(1.0 / info(x.dtype).eps)
    top = 32768 // unit - 1
    mantissa, own = parted(x)
    low = math.bitcast(mantissa, u16)
    field = own + math.max(math.min(exponent, exponent * 0 + 65536), exponent * 0 - 65536) + (16384 // unit - 2)
    significand = (low & (unit - 1)) | unit
    places = math.max(math.min(1 - field, field * 0 + 15), field * 0 + 1).to(u16)  # the bits a subnormal result drops
    kept = significand >> places
    rest = significand & ((places * 0 + 1 << places) - 1)
    half = places * 0 + 1 << (places - 1)
    rounded = kept + math.where(rest > half or (rest == half and (kept & 1) == 1), kept * 0 + 1, kept * 0)
    normal = (field.to(u16) * unit) | (low & (unit - 1))
    sized = math.where(field >= top, low * 0 + top * unit, math.where(field < 1, rounded, normal))
    held = (bits & 0x7FFF) == 0 or (bits & 0x7FFF) // unit == top
    return math.bitcast(math.where(held, bits, (bits & 0x8000) | sized), x.dtype)
