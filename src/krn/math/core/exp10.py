from ..._internals.forms import Analytic
from ..._internals.operation import native, operation
from ...compiler.dtypes import BF16, F16
from ...facts.targets import CPU, NV, Apple
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ...types.numbers.integer import i32, u64
from .. import cte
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


@exp10.specialize
def _(x: f16 | bf16):
    """10**x of a half on a device with no function for the type, on the integers of its bits.

    It is 2**(x * log2(10)), with log2(10) held to 51 binary places."""
    return _half_exp2_scaled(x, u64(cte.log2_10.scaled(51)), i32(51))


@exp10.specialize(target=CPU)
def _(x: f16 | bf16):
    """10**x of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = exp10(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else exp10(x.to(f64)).to(x.dtype)


@exp10.specialize(target=Apple)
def _(x: bf16):
    """10**x of a bf16 on an Apple GPU, which has no f64.

    It is the f32 function, and the integer form where f32 cannot settle the rounding (`_half_settled`)."""
    fast = exp10(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else _half_exp2_scaled(x, u64(cte.log2_10.scaled(51)), i32(51))
