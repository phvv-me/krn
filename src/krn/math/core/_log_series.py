from ...frontend.kernel import kernel
from ...types.numbers.integer import u64


@kernel
def _log_series(square: u64) -> u64:
    """1 + q/3 + q**2/5 + ... to the ninth power of q = `square` / 2**32, as a count of 2**-31.

    For q up to 0.03, the square of (v - 1) / (v + 1) with v in [sqrt(1/2), sqrt(2)), what is left out is below
    2**-45."""
    one = square * 0 + 2147483648
    total = one // 19
    for index in range(1, 10):
        total = one // (19 - 2 * index) + ((total * square) >> 32)
    return total
