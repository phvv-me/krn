from ._base import f32, i32, kernel, math


@kernel
def _two_to[K: i32](k: K):
    """2**k for an integer -127 <= k <= 127, from the bits of its exponent; 2**-127, which a GPU flushes, is 0."""
    return math.bitcast((k + 127) << 23, f32)
