from ._base import kernel, u64


@kernel
def _fixed_exp2(fraction: u64) -> u64:
    """2 to the power `fraction` / 2**64, a value in [1, 2), as a count of 2**-31."""
    step = ((fraction >> 32) * 2977044472) >> 32
    one = fraction * 0 + 2147483648
    value = one
    for index in range(1, 13):
        value = one + ((value * step) >> 32) // (13 - index)
    return value
