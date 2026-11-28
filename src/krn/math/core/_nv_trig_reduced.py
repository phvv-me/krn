from ._base import f32, kernel, u32
from .bitcast import bitcast
from .fma import fma


@kernel
def _nv_trig_reduced(a: f32) -> tuple[u32, f32]:
    """The quadrant word of `a` and its remainder by a quarter turn, as NVIDIA's half sine and cosine reduce it."""
    shifted = fma(a, 0.636619772, 12582912.0)
    turns = shifted - 12582912.0
    rest = fma(turns, -1.5707962512969971, a)
    return bitcast(shifted, u32), fma(turns, -7.5497894158615964e-08, rest)
