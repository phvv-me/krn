from ..._internals.forms import Versioned
from ..._internals.operation import operation
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ...types.numbers.integer import u16
from ._half_settled import _half_settled
from .bitcast import bitcast


@Versioned
@_libm
@operation
def asin[F: fp](x: F) -> F:
    """Inverse sine of x in radians, for x in [-1, 1]; an argument outside it gives NaN, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: sin, the inverse of asin on [-pi/2, pi/2].

    """
    intercepted_by_capture("math.asin")


@asin.specialize(target=CPU)
def _(x: f16 | bf16):
    """The arcsine of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = asin(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else asin(x.to(f64)).to(x.dtype)


@asin.specialize(target=Apple)
def _(x: bf16):
    """The arcsine of a bf16 on an Apple GPU: the f32 function, rounded once.

    That GPU reads a subnormal as zero. This function of a subnormal x rounds to x itself, so x is returned as it
    is, by a branch: a select of 2 bf16 values there reads a subnormal one as zero."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:  # a branch, not a select
        result = asin(x.to(f32)).to(x.dtype)
    return result


@asin.specialize(target=NV)
def _(x: f16):
    """The arcsine of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = asin(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = asin(x.to(f64)).to(x.dtype)
    return result
