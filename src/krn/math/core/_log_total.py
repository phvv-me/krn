from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.integer import i32, u1, u64
from ._shifted import _shifted


@kernel
def _log_total(power: i32, size: u64, exponent: i32, below: u1) -> tuple[u64, i32, u1]:
    """`power` plus a logarithm of size `size` * 2**exponent, below zero where `below`: the size of the sum, the
    exponent of its unit, and whether the sum is below zero.

    With no power the logarithm keeps its own unit, so a value beside one loses nothing. Otherwise both are counts
    of 2**-40; the logarithm is below one half, so the power gives the sign."""
    whole = math.abs(power).to(u64) << 40
    part = _shifted(size, exponent + 40)
    apart = (power < 0) != below  # of 2 signs: the logarithm is taken from the power
    joined = math.where(apart, whole - part, whole + part)
    lone = power == 0
    negative = math.where(lone, below, u1(power < 0))
    return math.where(lone, size, joined), math.where(lone, exponent, exponent * 0 - 40), negative
