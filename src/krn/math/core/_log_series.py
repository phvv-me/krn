from ._base import kernel, u64


@kernel
def _log_series(square: u64) -> u64:
    """1 + q/3 + q**2/5 + ... to the ninth power of q = `square` / 2**32, as a count of 2**-31."""
    one = square * 0 + 2147483648
    total = one // 19
    for index in range(1, 10):
        total = one // (19 - 2 * index) + ((total * square) >> 32)
    return total
