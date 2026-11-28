from ...types.numbers.integer import u1
from ._base import f32, fp, kernel, math, u32


@kernel
def _half_settled[H: fp](fast: f32, like: H) -> u1:
    """Whether the f32 result `fast` of a function rounds to the half type of `like` as the exact value does."""
    unit = int(1.0 / like.dtype.eps)
    dropped = 8388608 // unit
    low = math.bitcast(fast, u32) & (dropped - 1)
    clear = low <= dropped // 2 - 8 or low >= dropped // 2 + 8
    return u1(clear and abs(fast) >= 2.0 ** (2 - 16384 // unit))
