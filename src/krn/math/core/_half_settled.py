from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32, fp
from ...types.numbers.integer import u1, u32


@kernel
def _half_settled[H: fp](fast: f32, like: H) -> u1:
    """Whether the f32 result `fast` of a function rounds to the half type of `like` as the exact value does.

    Rounding an f32 to a half reads the bits the half drops, 13 for an f16 and 16 for a bf16. A function of f32 is
    good to a few of its last places, so the rounding is the exact value's unless those bits are within 8 of the
    middle of 2 neighbors. A result below the normal range of the half has its middle elsewhere and is not settled.
    No exact result of exp, log, sin, cos or tanh of a half is nearer than 2**-28.5 of itself to a middle (mpmath,
    every code), so the same function in f64 settles every value this one does not."""
    unit = int(1.0 / like.dtype.eps)
    dropped = 8388608 // unit  # 2**23 over the places the half keeps
    low = math.bitcast(fast, u32) & (dropped - 1)
    clear = low <= dropped // 2 - 8 or low >= dropped // 2 + 8
    return u1(clear and abs(fast) >= 2.0 ** (2 - 16384 // unit))
