from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp
from ..types.numbers.integer import i32, u1, u16, u64
from .half_directed import _is_finite, _parts
from .half_fused import _placed


@kernel
def _halved(root: u64, size: u64) -> u64:
    """One step of Newton's iteration toward the integer root of `size`, from a `root` not below it."""
    return (root + size // root) >> 1


@kernel
def _root(size: u64) -> u64:
    """The integer part of the square root of a size in [2**60, 2**62)."""
    first = _halved(size * 0 + 2147483648, size)
    second = _halved(first, size)
    third = _halved(second, size)
    fourth = _halved(third, size)
    fifth = _halved(fourth, size)
    sixth = _halved(fifth, size)
    return sixth - 1 if sixth * sixth > size else sixth


@kernel
def _squares[H: fp](a: H, b: H) -> tuple[u64, i32]:
    """The sum of the squares of 2 finite values as an integer, and the exponent field of the unit its root has."""
    first, high = _parts(a)
    second, low = _parts(b)
    ahead = high >= low
    apart = high - low if ahead else low - high
    near = math.min(apart, apart * 0 + 20)
    lifted = (first if ahead else second).to(u64) << near.to(u64)
    under = (second if ahead else first).to(u64)
    small = (under * 0 + 1 if under != 0 else under * 0) if apart > 20 else under * under
    return lifted * lifted + small, math.max(high, low) - near


@kernel
def _rooted(total: u64) -> tuple[u64, i32]:
    """The square root of a nonzero sum as an integer of 31 bits with a sticky bit under it, and the places the
    root was shifted up to get there."""
    places = (math.clz(total).to(i32) - 2) // 2
    lifted = total << (places * 2).to(u64)
    root = _root(lifted)
    return (root << 1) | (root * 0 if root * root == lifted else root * 0 + 1), places


@kernel
def length[H: fp](x: H, y: H) -> H:
    """sqrt(x * x + y * y) rounded once to nearest, ties to even.

    An infinity beside anything is an infinity, and else a NaN beside anything is a NaN."""
    unit = int(1.0 / x.dtype.eps)
    total, field = _squares(x, y)
    size, places = _rooted(total * 0 + 1 if total == 0 else total)
    exponent = field - (16384 // unit - 1) - (10 if unit == 1024 else 7) - places - 1
    bits = size.to(u16) * 0 if total == 0 else _placed(x, size, exponent, u1(0), u1(1))
    top = (32768 // unit - 1) * unit
    endless = (math.bitcast(x, u16) & 0x7FFF) == top or (math.bitcast(y, u16) & 0x7FFF) == top
    special = math.bitcast(bits * 0 + top, x.dtype) if endless else x + y
    return math.bitcast(bits, x.dtype) if _is_finite(x) and _is_finite(y) else special
