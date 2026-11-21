from ..._internals.forms import Analytic
from ..._internals.operation import operation
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ...types.numbers.integer import u16
from ._half_settled import _half_settled
from .bitcast import bitcast


@Analytic
@_libm
@operation
def atanh[F: fp](x: F) -> F:
    """Inverse hyperbolic tangent of x for x in (-1, 1); x equal to plus or minus 1 gives plus or minus infinity, an
    argument outside [-1, 1] gives NaN, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 5 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: tanh, the inverse of atanh.

    """
    intercepted_by_capture("math.atanh")


@atanh.specialize(target=CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic tangent of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = atanh(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else atanh(x.to(f64)).to(x.dtype)


@atanh.specialize(target=Apple)
def _(x: bf16):
    """The inverse hyperbolic tangent of a bf16 on an Apple GPU: the f32 function, rounded once.

    That GPU reads a subnormal as zero. This function of a subnormal x rounds to x itself, so x is returned as it
    is, by a branch: a select of 2 bf16 values there reads a subnormal one as zero."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:  # a branch, not a select
        result = atanh(x.to(f32)).to(x.dtype)
    return result


@atanh.specialize(target=NV)
def _(x: f16):
    """The inverse hyperbolic tangent of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = atanh(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = atanh(x.to(f64)).to(x.dtype)
    return result
