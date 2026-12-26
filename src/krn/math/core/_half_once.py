from ...frontend.kernel import Kernel
from ._base import bf16, f32, fp, kernel, u16
from .bitcast import bitcast


@kernel
def _half_once(x: bf16, function: Kernel[..., fp]) -> bf16:
    """`function` of a bf16 on a GPU with no f64.

    The f32 result is rounded once, and a zero or a subnormal stays as it is."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:
        result = function(x.to(f32)).to(x.dtype)
    return result
