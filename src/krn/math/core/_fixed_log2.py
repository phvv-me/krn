from ...types.numbers.integer import u1
from ._base import i32, kernel, math, u64
from ._log_series import _log_series
from ._shifted import _shifted
from .umul64hi import umul64hi


@kernel
def _fixed_log2(centered: u64) -> tuple[u64, i32, u1]:
    """The base-two logarithm of v = `centered` / 2**62, for v in [sqrt(1/2), sqrt(2)): its size as an integer, the
    exponent of that integer's unit, and whether the logarithm is below zero."""
    one = centered * 0 + 4611686018427387904
    below = centered < one
    numerator = one - centered if below else centered - one
    lift = math.clz(math.max(numerator, one * 0 + 1)).to(i32)
    quotient = (numerator << lift.to(u64)) // ((centered + one) >> 32)
    plain = _shifted(quotient, -lift)
    factor = _log_series((plain * plain) >> 32)
    size = umul64hi((quotient >> 2) * factor, one * 0 + 6653256548922161246)
    return size, -(58 + lift), u1(below)
