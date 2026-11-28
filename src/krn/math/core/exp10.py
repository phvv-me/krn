from ..._internals.forms import Analytic
from ...compiler.dtypes import BF16
from .. import cte
from ._base import CPU, F16, NV, Apple, _libm, bf16, f16, f32, f64, fp, i32, native, operation, u64
from ._half_exp2_scaled import _half_exp2_scaled
from ._half_settled import _half_settled
from .exp2 import exp2


@Analytic
@_libm
@native(NV, nvvm={F16: "libm.exp10", BF16: "libm.exp10"})
@operation
def exp10[F: fp](x: F) -> F:
    """IEEE base-ten exponential; overflow returns infinity, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (exp10 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return exp2(x * 3.321928094887362)


@exp10.on
def _(x: f16 | bf16):
    """10**x of a half on a device with no function for the type, on the integers of its bits."""
    return _half_exp2_scaled(x, u64(cte.log2_10.scaled(51)), i32(51))


@exp10.on(CPU)
def _(x: f16 | bf16):
    """10**x of a half on a CPU, exact on every code."""
    fast = exp10(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else exp10(x.to(f64)).to(x.dtype)


@exp10.on(Apple)
def _(x: bf16):
    """10**x of a bf16 on an Apple GPU, which has no f64."""
    fast = exp10(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else _half_exp2_scaled(x, u64(cte.log2_10.scaled(51)), i32(51))
