from ...frontend.kernel import kernel
from ...types import f32
from .where import where


@kernel
def _pow2(n):
    """2**n for an integer tile 0 <= n <= 127, the product of the powers of two named by its bits (exact)."""
    p = where((n & 1) == 1, f32(2.0), f32(1.0))
    p = p * where((n & 2) == 2, f32(4.0), f32(1.0))
    p = p * where((n & 4) == 4, f32(16.0), f32(1.0))
    p = p * where((n & 8) == 8, f32(256.0), f32(1.0))
    p = p * where((n & 16) == 16, f32(65536.0), f32(1.0))
    p = p * where((n & 32) == 32, f32(4294967296.0), f32(1.0))
    return p * where((n & 64) == 64, f32(1.8446744073709552e19), f32(1.0))
