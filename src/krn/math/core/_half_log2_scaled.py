from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ...types.numbers.integer import i32, u1, u64
from ..half_fused import _placed
from ._fixed_log2 import _fixed_log2
from ._half_centered import _half_centered
from ._half_log_edges import _half_log_edges
from ._log_total import _log_total
from ._shifted import _shifted
from .umul64hi import umul64hi


@kernel
def _half_log2_scaled[H: fp](x: H, factor: u64) -> H:
    """The base-two logarithm of a half x times `factor` / 2**62, rounded once to nearest, on the integers of its bits.

    x is a power of two times a significand beside one; the logarithm of the significand is an integer series
    (`_fixed_log2`), the power is added to it exactly, the sum is scaled, and the result is placed in the type with
    one rounding. No float is computed, of the type or of any other. Zero gives minus infinity, a value below zero
    a NaN."""
    power, centered = _half_centered(x)
    size, exponent, below = _fixed_log2(centered)
    total, place, negative = _log_total(power, size, exponent, below)
    lift = math.clz(math.max(total, total * 0 + 1)).to(i32) - 1
    scaled = umul64hi(_shifted(total, lift), factor)
    bits = _placed(x, math.max(scaled, scaled * 0 + 1), place - lift + 2, u1(0), u1(1))
    signed = bits | math.where(negative, bits * 0 + 0x8000, bits * 0)
    return _half_log_edges(x, math.where(scaled == 0, x * 0.0, math.bitcast(signed, x.dtype)))
