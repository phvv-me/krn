from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.integer import i32, u1, u64
from ._log_series import _log_series
from ._shifted import _shifted
from .umul64hi import umul64hi


@kernel
def _fixed_log2(centered: u64) -> tuple[u64, i32, u1]:
    """The base-two logarithm of v = `centered` / 2**62, for v in [sqrt(1/2), sqrt(2)): its size as an integer, the
    exponent of that integer's unit, and whether the logarithm is below zero.

    ln v = 2 w (1 + w**2/3 + w**4/5 + ...) with w = (v - 1) / (v + 1). The size of v - 1 is shifted up as far as
    64 bits allow before the one division, so w keeps 32 significant bits however close v is to one."""
    one = centered * 0 + 4611686018427387904
    below = centered < one
    numerator = math.where(below, one - centered, centered - one)
    lift = math.clz(math.max(numerator, one * 0 + 1)).to(i32)
    quotient = (numerator << lift.to(u64)) // ((centered + one) >> 32)  # w as a count of 2**-(32 + lift)
    plain = _shifted(quotient, -lift)  # w as a count of 2**-32
    factor = _log_series((plain * plain) >> 32)
    size = umul64hi((quotient >> 2) * factor, one * 0 + 6653256548922161246)  # times log2(e), a count of 2**-62
    return size, -(58 + lift), u1(below)
