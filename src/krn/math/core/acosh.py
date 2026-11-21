from ..._internals.forms import Analytic
from ..._internals.operation import operation
from ...facts.targets import CPU, NV
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ._half_settled import _half_settled


@Analytic
@_libm
@operation
def acosh[F: fp](x: F) -> F:
    """Inverse hyperbolic cosine of x for x in [1, inf); an argument below 1 gives NaN, an infinite argument gives
    infinity, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 4 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: cosh, the inverse of acosh on [0, inf).

    """
    intercepted_by_capture("math.acosh")


@acosh.specialize(target=CPU)
def _(x: f16 | bf16):
    """The inverse hyperbolic cosine of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = acosh(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else acosh(x.to(f64)).to(x.dtype)


@acosh.specialize(target=NV)
def _(x: f16):
    """The inverse hyperbolic cosine of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = acosh(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = acosh(x.to(f64)).to(x.dtype)
    return result
