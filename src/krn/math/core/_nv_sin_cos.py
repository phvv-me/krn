from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ...types.numbers.integer import u32
from .fma import fma


@kernel
def _nv_sin_cos(x: f32, quadrant: u32) -> f32:
    """The sine of a reduced `x`, or its cosine where bit 0 of `quadrant` is set, negated where bit 1 is.

    This is `__internal_sin_cos_kernel` of NVIDIA's `cuda_fp16.hpp`, with its coefficients: one polynomial of 4
    fused steps serves both functions."""
    square = x * x
    cosine = quadrant & 1 != 0
    eighth = f32(2.44331571e-5) if cosine else f32(-1.95152959e-4)
    sixth = f32(-1.38873163e-3) if cosine else f32(8.33216087e-3)
    fourth = f32(4.16666457e-2) if cosine else f32(-1.66666546e-1)
    second = f32(-0.5) if cosine else f32(0.0)
    inner = fma(eighth, square, sixth, square, fourth, square, second)
    value = fma(inner, square if cosine else x, f32(1.0) if cosine else x)
    return -value if quadrant & 2 != 0 else value
