from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ...types.numbers.integer import u32
from .bitcast import bitcast
from .fma import fma


@kernel
def _nv_trig_reduced(a: f32) -> tuple[u32, f32]:
    """The quadrant word of `a` and its remainder by a quarter turn, as NVIDIA's half sine and cosine reduce it.

    This is `__internal_trig_reduction_kernel` of `cuda_fp16.hpp`: the count of quarter turns is read from the low
    bits of `a * 2/pi + 1.5 * 2**23`, and pi/2 is taken off in 2 parts with fused products."""
    shifted = fma(a, 0.636619772, 12582912.0)
    turns = shifted - 12582912.0
    rest = fma(turns, -1.5707962512969971, a)
    return bitcast(shifted, u32), fma(turns, -7.5497894158615964e-08, rest)
