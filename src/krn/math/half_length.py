"""The length sqrt(a * a + b * b) of 2 half precision values with one rounding, on the integers of their bits.

The square of a significand of 11 bits has 22, so the sum of the 2 squares is an exact integer in a `u64` once the
significand of the larger power of two is shifted up to the other's unit, by 20 places at most; past that distance the
smaller square lies below every place the rounding reads and is kept as one sticky bit. The sum is shifted by an even
count until its first bit is bit 60 or 61, its integer root is found by Newton's iteration on integers, and a
remainder is one more sticky bit. That root, of 31 bits and a sticky one, is rounded once to the type by the step the
fused product uses (`half_fused`). No square overflows or underflows, and no float is computed at all.

`krn.math` registers the row for `f16` and `bf16` where a target has no `hypot` for the type.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types import info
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
    """The integer part of the square root of a size in [2**60, 2**62).

    The iteration starts at 2**31, which is not below the root, and comes down to it in 6 steps; it can end one
    above where the next square is one past the size, which the last comparison takes back."""
    first = _halved(size * 0 + 2147483648, size)
    second = _halved(first, size)
    third = _halved(second, size)
    fourth = _halved(third, size)
    fifth = _halved(fourth, size)
    sixth = _halved(fifth, size)
    return math.where(sixth * sixth > size, sixth - 1, sixth)


@kernel
def _squares[H: fp](a: H, b: H) -> tuple[u64, i32]:
    """The sum of the squares of 2 finite values as an integer, and the exponent field of the unit its root has.

    The sum is exact where the 2 exponent fields are 20 or fewer apart; farther, the smaller square is one sticky
    unit under a square whose root is the larger value itself."""
    first, high = _parts(a)
    second, low = _parts(b)
    ahead = high >= low
    apart = math.where(ahead, high - low, low - high)
    near = math.min(apart, apart * 0 + 20)
    lifted = math.where(ahead, first, second).to(u64) << near.to(u64)
    under = math.where(ahead, second, first).to(u64)
    small = math.where(apart > 20, math.where(under != 0, under * 0 + 1, under * 0), under * under)
    return lifted * lifted + small, math.max(high, low) - near


@kernel
def _rooted(total: u64) -> tuple[u64, i32]:
    """The square root of a nonzero sum as an integer of 31 bits with a sticky bit under it, and the places the
    root was shifted up to get there.

    The sum is shifted by an even count to [2**60, 2**62), and a remainder of its integer root sets the sticky bit."""
    places = (math.clz(total).to(i32) - 2) // 2
    lifted = total << (places * 2).to(u64)
    root = _root(lifted)
    return (root << 1) | math.where(root * root == lifted, root * 0, root * 0 + 1), places


@kernel
def length[H: fp](x: H, y: H) -> H:
    """sqrt(x * x + y * y) rounded once to nearest, ties to even.

    An infinity beside anything is an infinity, and else a NaN beside anything is a NaN."""
    unit = int(1.0 / info(x.dtype).eps)
    total, field = _squares(x, y)
    size, places = _rooted(math.where(total == 0, total * 0 + 1, total))
    exponent = field - (16384 // unit - 1) - (10 if unit == 1024 else 7) - places - 1
    bits = math.where(total == 0, size.to(u16) * 0, _placed(x, size, exponent, u1(0), u1(1)))
    top = (32768 // unit - 1) * unit  # the bits of an infinity
    endless = (math.bitcast(x, u16) & 0x7FFF) == top or (math.bitcast(y, u16) & 0x7FFF) == top
    special = math.where(endless, math.bitcast(bits * 0 + top, x.dtype), x + y)
    return math.where(_is_finite(x) and _is_finite(y), math.bitcast(bits, x.dtype), special)
