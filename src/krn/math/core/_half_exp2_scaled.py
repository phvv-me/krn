from ...types.numbers.integer import u1
from ..half_directed import _is_finite
from ..half_fused import _placed
from ._base import fp, i32, kernel, math, u64
from ._fixed_exp2 import _fixed_exp2
from ._half_scaled_split import _half_scaled_split


@kernel
def _half_exp2_scaled[H: fp](x: H, factor: u64, places: i32) -> H:
    """2 to the power x * factor / 2**places for a half x, rounded once to nearest, on the integers of its bits."""
    whole, rest = _half_scaled_split(x, factor, places)
    bits = _placed(x, _fixed_exp2(rest), whole - 31, u1(0), u1(1))
    finite = math.bitcast(bits, x.dtype)
    return finite if _is_finite(x) else x if x > 0.0 else math.where(x < 0.0, 0.0, x)
