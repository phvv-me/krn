from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ...types.numbers.integer import i32, u1, u64
from ..half_directed import _is_finite
from ..half_fused import _placed
from ._fixed_exp2 import _fixed_exp2
from ._half_scaled_split import _half_scaled_split


@kernel
def _half_exp2_scaled[H: fp](x: H, factor: u64, places: i32) -> H:
    """2 to the power x * factor / 2**places for a half x, rounded once to nearest, on the integers of its bits.

    The exponent is split into its whole part and a fraction of 64 bits, the power of the fraction is an integer of
    unit 2**-31 (`_fixed_exp2`), and that integer is placed in the type with one rounding. No float is computed, of
    the type or of any other, so the result is the same on every device."""
    whole, rest = _half_scaled_split(x, factor, places)
    bits = _placed(x, _fixed_exp2(rest), whole - 31, u1(0), u1(1))
    finite = math.bitcast(bits, x.dtype)
    return math.where(_is_finite(x), finite, math.where(x > 0.0, x, math.where(x < 0.0, 0.0, x)))
