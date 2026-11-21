from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ...types.numbers.integer import u32
from .fma import fma
from .where import where


@kernel
def _nv_sin_cos(x: f32, quadrant: u32) -> f32:
    """The sine of a reduced `x`, or its cosine where bit 0 of `quadrant` is set, negated where bit 1 is.

    This is `__internal_sin_cos_kernel` of NVIDIA's `cuda_fp16.hpp`, with its coefficients: one polynomial of 4
    fused steps serves both functions."""
    square = x * x
    cosine = quadrant & 1 != 0
    eighth = where(cosine, f32(2.44331571e-5), f32(-1.95152959e-4))
    sixth = where(cosine, f32(-1.38873163e-3), f32(8.33216087e-3))
    fourth = where(cosine, f32(4.16666457e-2), f32(-1.66666546e-1))
    second = where(cosine, f32(-0.5), f32(0.0))
    inner = fma(eighth, square, sixth, square, fourth, square, second)
    value = fma(inner, where(cosine, square, x), where(cosine, f32(1.0), x))
    return where(quadrant & 2 != 0, -value, value)
