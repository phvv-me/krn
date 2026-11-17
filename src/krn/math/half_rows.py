"""The half precision rows of the functions of `krn.math` that depend on the grid of the operand's own type.

A float function of a half precision operand computes in float32 and rounds once, which is right wherever the result
is a number near the exact one. It is wrong where the function is about the grid itself: the next float, the spacing,
a result rounded toward a side, or one rounding of a fused product. Each row here answers on the grid of `f16` or
`bf16`. The grid is walked through the value's bits, an integer that counts the floats of one sign upward. A directed
function rounds its float32 form toward the same side and then narrows toward that side, which is the directed
rounding of the exact value, since every half precision value is a float32. `krn.math` registers each row on its
function for the half precision types.

The directed rows inherit the open range of the float32 ones (`directed.py`): a nonzero float32 result below 2**-126.
No `f16` operand reaches it, since the smallest nonzero product of two is 2**-48. A fused product of `bf16` operands
below 2**-126, or one that overflows float32, is the open range of `fused`.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import f32, fp
from ..types.numbers.integer import i32, u16, u32
from . import rounded
from .directed import _sum_error


@kernel
def _above[H: fp](x: H) -> H:
    """The half precision value next above a finite x or minus infinity.

    Zero of either sign steps to the smallest subnormal. The sign and the size are read from the bits, so a target
    that compares a subnormal as zero still steps from it."""
    bits = math.bitcast(x, u16)
    size = bits & 0x7FFF
    positive = math.where(size == 0, 0x0001, bits + 1)
    return math.bitcast(math.where(bits == size, positive, math.where(size == 0, 0x0001, bits - 1)), x.dtype)


@kernel
def _below[H: fp](x: H) -> H:
    """The half precision value next below a finite x or plus infinity.

    Zero of either sign steps to the negative smallest subnormal, read from the bits as `_above` reads it."""
    bits = math.bitcast(x, u16)
    size = bits & 0x7FFF
    negative = math.where(size == 0, 0x8001, bits + 1)
    return math.bitcast(math.where(bits == size, math.where(size == 0, 0x8001, bits - 1), negative), x.dtype)


@kernel
def _narrowed_down[H: fp](wide: f32, like: H) -> H:
    """The largest value of the type of `like` not above `wide`: the nearest one, or the one below it."""
    near = wide.to(like.dtype)
    return _below(near) if near.to(f32) > wide else near


@kernel
def _narrowed_up[H: fp](wide: f32, like: H) -> H:
    """The smallest value of the type of `like` not below `wide`: the nearest one, or the one above it."""
    near = wide.to(like.dtype)
    return _above(near) if near.to(f32) < wide else near


@kernel
def _narrowed_inward[H: fp](wide: f32, like: H) -> H:
    """The value of the type of `like` on the side of zero of `wide`."""
    return _narrowed_down(wide, like) if wide > 0.0 else _narrowed_up(wide, like)


@kernel
def _odd_sum(product: f32, addend: f32) -> f32:
    """product + addend rounded to odd.

    An inexact sum is the float32 beside the exact sum whose last bit is set."""
    total = product + addend
    error = _sum_error(product, addend)
    bits = math.bitcast(total, u32)
    inexact = error - error == 0.0 and error != 0.0
    outward = math.where((error > 0.0) == (total > 0.0), bits + 1, bits - 1)  # the float32 next toward the exact sum
    return math.bitcast(math.where(inexact and (bits & 1) == 0, outward, bits), f32)


def following[H: fp](x: H, y: H) -> H:
    """The next value of the operand's type after x toward y.

    It is y where the two are equal, and a NaN where either is one."""
    step = _above(x) if y > x else _below(x)
    return x + y if x != x or y != y else y if x == y else step


def scaled[H: fp](x: H, exponent: i32) -> H:
    """x * 2**exponent, scaled in float32, where it is exact, and rounded once to the operand's type."""
    return math.ldexp(x.to(f32), exponent).to(x.dtype)


def fused[H: fp](a: H, b: H, c: H) -> H:
    """a * b + c rounded once to the operand's type.

    The product is exact in float32, and the sum is rounded to odd there: an inexact sum sets its last bit, so the
    narrowing sees which side of a tie the exact sum lies on, and rounds as the exact sum does (Boldo and Melquiond,
    2008). A `bf16` product overflows float32 from 2**128 where the sum with c may still be finite: there a quarter
    of the product and a quarter of c are summed, and the narrowed sum is multiplied by 4, which is exact or the
    overflow of the sum itself. A `bf16` product is not exact in float32 below 2**-126, which is the open range."""
    wide_a, wide_b, wide_c = a.to(f32), b.to(f32), c.to(f32)
    product = wide_a * wide_b
    finite = wide_a - wide_a == 0.0 and wide_b - wide_b == 0.0
    past = math.isinf(product) and finite
    near = _odd_sum(product, wide_c).to(a.dtype)
    far = (_odd_sum(wide_a * 0.25 * wide_b, wide_c * 0.25).to(a.dtype).to(f32) * 4.0).to(a.dtype)
    # a finite product beside an infinite c is that c, whatever the float32 product overflowed to
    return c if finite and math.isinf(wide_c) else far if past else near


def sum_down[H: fp](a: H, b: H) -> H:
    return _narrowed_down(rounded.add_rd(a.to(f32), b.to(f32)), a)


def sum_up[H: fp](a: H, b: H) -> H:
    return _narrowed_up(rounded.add_ru(a.to(f32), b.to(f32)), a)


def sum_inward[H: fp](a: H, b: H) -> H:
    return _narrowed_inward(rounded.add_rz(a.to(f32), b.to(f32)), a)


def product_down[H: fp](a: H, b: H) -> H:
    return _narrowed_down(rounded.mul_rd(a.to(f32), b.to(f32)), a)


def product_up[H: fp](a: H, b: H) -> H:
    return _narrowed_up(rounded.mul_ru(a.to(f32), b.to(f32)), a)


def product_inward[H: fp](a: H, b: H) -> H:
    return _narrowed_inward(rounded.mul_rz(a.to(f32), b.to(f32)), a)


def quotient_down[H: fp](a: H, b: H) -> H:
    return _narrowed_down(rounded.div_rd(a.to(f32), b.to(f32)), a)


def quotient_up[H: fp](a: H, b: H) -> H:
    return _narrowed_up(rounded.div_ru(a.to(f32), b.to(f32)), a)


def quotient_inward[H: fp](a: H, b: H) -> H:
    return _narrowed_inward(rounded.div_rz(a.to(f32), b.to(f32)), a)


def reciprocal_down[H: fp](x: H) -> H:
    return _narrowed_down(rounded.recip_rd(x.to(f32)), x)


def reciprocal_up[H: fp](x: H) -> H:
    return _narrowed_up(rounded.recip_ru(x.to(f32)), x)


def reciprocal_inward[H: fp](x: H) -> H:
    return _narrowed_inward(rounded.recip_rz(x.to(f32)), x)


def root_down[H: fp](x: H) -> H:
    return _narrowed_down(rounded.sqrt_rd(x.to(f32)), x)


def root_up[H: fp](x: H) -> H:
    return _narrowed_up(rounded.sqrt_ru(x.to(f32)), x)


def fused_down[H: fp](a: H, b: H, c: H) -> H:
    return _narrowed_down(rounded.fma_rd(a.to(f32), b.to(f32), c.to(f32)), a)


def fused_up[H: fp](a: H, b: H, c: H) -> H:
    return _narrowed_up(rounded.fma_ru(a.to(f32), b.to(f32), c.to(f32)), a)


def fused_inward[H: fp](a: H, b: H, c: H) -> H:
    return _narrowed_inward(rounded.fma_rz(a.to(f32), b.to(f32), c.to(f32)), a)
