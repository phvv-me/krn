from ...frontend.kernel import kernel
from ...types import f32, u32
from ._pow2 import _pow2


@kernel
def _two_to(k):
    """2**k for an integer tile -127 <= k <= 127: 1 / 2**a for a negative k, exact while the power stays normal."""
    p = _pow2((-k if k < 0 else k).to(u32))
    return f32(1.0) / p if k < 0 else p
