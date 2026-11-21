from ..._internals.forms import Versioned
from ..._internals.operation import native, operation
from ...compiler.dtypes import BF16, F16
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ...types.numbers.integer import u16, u64
from ._half_log2_scaled import _half_log2_scaled
from ._half_settled import _half_settled
from .bitcast import bitcast


@Versioned
@_libm
@native(NV, nvvm={F16: "libm.log2", BF16: "libm.log2"})
@operation
def log2[F: fp](x: F) -> F:
    """Base-two logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives infinity.

    Measured on the CPU host (neon), sampled: 0.500 ULP worst over 8,323,071 finite results of the f32 patterns.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (log2 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.log2")


@log2.specialize
def _(x: f16 | bf16):
    """The base-two logarithm of a half on a device with no function for the type.

    It is computed on the integers of the bits of x."""
    return _half_log2_scaled(x, u64(4611686018427387904))


@log2.specialize(target=CPU)
def _(x: f16 | bf16):
    """The base-two logarithm of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = log2(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else log2(x.to(f64)).to(x.dtype)


@log2.specialize(target=Apple)
def _(x: bf16):
    """The base-two logarithm of a bf16 on an Apple GPU, which has no f64 and reads a subnormal as zero.

    It is the f32 function, and the integer form where f32 cannot settle the rounding or x is no normal number."""
    fast = log2(x.to(f32))
    settled = (bitcast(x, u16) & 0x7F80) != 0 and _half_settled(fast, x)
    return fast.to(x.dtype) if settled else _half_log2_scaled(x, u64(4611686018427387904))
