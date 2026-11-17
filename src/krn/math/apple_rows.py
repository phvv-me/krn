"""Rows of libm functions for the Apple GPU, where Metal has no function or a less exact one.

`krn.math` registers each row on its function for `f32` on the Apple target. A row that reads the bits of its operand
is for a scalar or a tensor element: the bits of a tile are not read yet, so a tile keeps the row beside it.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp
from ..types.numbers.integer import i32


def log1p_kahan[F: fp](x: F) -> F:
    """log(1 + x) by Kahan's correction, the row of a tile.

    It is log(total) / (total - 1) * x with total = 1 + x, and x itself where total rounds to one: 3.92 ulp on normal
    float32 inputs on apple_m4."""
    total = 1.0 + x
    value = math.log(total) / (total - 1.0) * x
    return x if total == 1.0 else value if (math.isfinite(total) or x < 0.0) else x


def log1p_fdlibm[F: fp](x: F) -> F:
    """log(1 + x) by fdlibm's log1pf, in float32 arithmetic.

    1 + x is reduced to 2**k m with m in [sqrt(2)/2, sqrt(2)), and log(m) is 2 atanh(ratio) with ratio = rest /
    (2 + rest) and rest = m - 1 (`_log1p_reduced`). Over a sixteenth of the float32 inputs the largest error on
    apple_m4 is 0.55 ulp."""
    exponent, rest, carry = _log1p_reduced(x)
    ratio = rest / (2.0 + rest)
    square = ratio * ratio
    fourth = square * square
    odd = square * math.polyval(fourth, (0.66666662693, 0.28498786688))
    series = odd + fourth * math.polyval(fourth, (0.40000972152, 0.24279078841))
    half_square = 0.5 * rest * rest
    low = exponent * 9.0580006145e-06 + carry
    value = ratio * (half_square + series) + low - half_square + rest + exponent * 6.9313812256e-01
    return _log1p_edges(x, value)


@kernel
def _log1p_reduced[F: fp](x: F) -> tuple[F, F, F]:
    """The exponent k of 1 + x = 2**k m as a float, rest = m - 1, and the correction that carries the rounding of 1 + x.

    For x in (-0.2929, 0.4142) k is 0 and rest is x itself, so nothing rounds before the series. Elsewhere k and m
    are read from the bits of 1 + x, shifted so that the exponent rolls over at sqrt(2), and the correction is the
    part of x that 1 + x dropped, over 1 + x; from k = 25 on it is below the last place."""
    total = 1.0 + x
    shifted = math.bitcast(total, i32) + 0x004AFB0D
    near = (x > -0.29289323091506958) and (x < 0.41421353816986084)
    k = math.where(near, 0, (shifted >> 23) - 127)
    rest = math.where(near, x, math.bitcast((shifted & 0x007FFFFF) + 0x3F3504F3, x.dtype) - 1.0)
    dropped = math.where(k >= 2, 1.0 - (total - x), x - (total - 1.0)) / total
    return k.to(x.dtype), rest, math.where(near or (k >= 25), x * 0.0, dropped)


@kernel
def _log1p_edges[F: fp](x: F, value: F) -> F:
    """`value` with the edges of log1p: x itself where it is tiny, a NaN or +infinity, and the device's log of
    1 + x at -1 and below, which is -infinity and NaN."""
    value = math.where(math.abs(x) < 5.9604644775390625e-08, x, value)
    value = math.where(x <= -1.0, math.log(1.0 + x), value)
    return math.where((x != x) or (x > 3.4028234663852886e38), x, value)
