from ...compiler.dtypes import BF16
from ._base import (
    CPU,
    F16,
    NV,
    Apple,
    Versioned,
    _libm,
    bf16,
    f16,
    f32,
    f64,
    fp,
    i32,
    intercepted_by_capture,
    native,
    operation,
    u64,
)
from ._half_exp2_scaled import _half_exp2_scaled
from ._half_settled import _half_settled


@Versioned
@_libm
@native(NV, nvvm={F16: "libm.exp2", BF16: "libm.exp2"})
@operation
def exp2[F: fp](x: F) -> F:
    """IEEE base-two exponential; overflow returns infinity, never an exception.

    Measured on the CPU host (neon), sampled: 0.514 ULP worst over 8,813,569 finite results of the f32 patterns.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (exp2 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.exp2")


@exp2.on
def _(x: f16 | bf16):
    """2**x of a half on a device with no function for the type, on the integers of its bits."""
    return _half_exp2_scaled(x, u64(1), i32(0))


@exp2.on(CPU)
def _(x: f16 | bf16):
    """2**x of a half on a CPU, exact on every code."""
    fast = exp2(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else exp2(x.to(f64)).to(x.dtype)


@exp2.on(Apple)
def _(x: bf16):
    """2**x of a bf16 on an Apple GPU, which has no f64."""
    fast = exp2(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else _half_exp2_scaled(x, u64(1), i32(0))
