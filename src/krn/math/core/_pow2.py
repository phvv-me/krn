from ...frontend.kernel import kernel
from ...types import f32


@kernel
def _pow2(n):
    """2**n for an integer tile 0 <= n <= 127, the product of the powers of two named by its bits (exact)."""
    p = f32(2.0) if (n & 1) == 1 else f32(1.0)
    p = p * (f32(4.0) if (n & 2) == 2 else f32(1.0))
    p = p * (f32(16.0) if (n & 4) == 4 else f32(1.0))
    p = p * (f32(256.0) if (n & 8) == 8 else f32(1.0))
    p = p * (f32(65536.0) if (n & 16) == 16 else f32(1.0))
    p = p * (f32(4294967296.0) if (n & 32) == 32 else f32(1.0))
    return p * (f32(1.8446744073709552e19) if (n & 64) == 64 else f32(1.0))
