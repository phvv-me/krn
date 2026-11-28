from ...compiler.dtypes import BF16
from .. import cte
from ._base import CPU, F16, NV, Apple, Versioned, _libm, bf16, f16, f32, f64, fp, native, operation, u16, u64
from ._half_log2_scaled import _half_log2_scaled
from ._half_settled import _half_settled
from .bitcast import bitcast
from .log2 import log2


@Versioned
@_libm
@native(NV, nvvm={F16: "libm.log10", BF16: "libm.log10"})
@operation
def log10[F: fp](x: F) -> F:
    """Base-ten logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives infinity.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (log10 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return log2(x) * 0.3010299956639812


@log10.on
def _(x: f16 | bf16):
    """The base-ten logarithm, the base-two one times log10(2), of a half on a device with no function for the type."""
    return _half_log2_scaled(x, u64(cte.log10_2.scaled(62)))


@log10.on(CPU)
def _(x: f16 | bf16):
    """The base-ten logarithm of a half on a CPU, exact on every code."""
    fast = log10(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else log10(x.to(f64)).to(x.dtype)


@log10.on(Apple)
def _(x: bf16):
    """The base-ten logarithm of a bf16 on an Apple GPU, which has no f64 and reads a subnormal as zero."""
    fast = log10(x.to(f32))
    settled = (bitcast(x, u16) & 0x7F80) != 0 and _half_settled(fast, x)
    return fast.to(x.dtype) if settled else _half_log2_scaled(x, u64(cte.log10_2.scaled(62)))
