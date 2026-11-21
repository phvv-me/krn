from ...frontend.kernel import kernel
from ...types.numbers.integer import u64


@kernel
def _fixed_exp2(fraction: u64) -> u64:
    """2 to the power `fraction` / 2**64, a value in [1, 2), as a count of 2**-31.

    It is e**t for t = fraction * ln 2, by the series of e**t in nested form, 1 + t (1 + t/2 (1 + t/3 (...))), 12
    deep, which leaves less than 2**-34 of the value. Each product is of 2 counts of 32 bits, so it is exact in 64."""
    step = ((fraction >> 32) * 2977044472) >> 32  # t as a count of 2**-32
    one = fraction * 0 + 2147483648
    value = one
    for index in range(1, 13):
        value = one + ((value * step) >> 32) // (13 - index)
    return value
