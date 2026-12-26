from ...frontend.kernel import Kernel
from ._base import f32, f64, fp, kernel
from ._half_settled import _half_settled


@kernel
def _half_exact[H: fp](x: H, function: Kernel[..., fp]) -> H:
    """`function` of a half, exact on every code.

    The f32 result serves where it rounds as the exact value does, and the f64 one elsewhere."""
    fast = function(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = function(x.to(f64)).to(x.dtype)
    return result
