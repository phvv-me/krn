from ..._internals.forms import Versioned
from ..._internals.operation import operation
from ...facts.targets import CPU, NV
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ._half_settled import _half_settled


@Versioned
@_libm
@operation
def acos[F: fp](x: F) -> F:
    """Inverse cosine of x in radians, in [0, pi], for x in [-1, 1]; an argument outside it gives NaN, and a NaN
    argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: cos, the inverse of acos on [0, pi].

    """
    intercepted_by_capture("math.acos")


@acos.specialize(target=CPU)
def _(x: f16 | bf16):
    """The arccosine of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = acos(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else acos(x.to(f64)).to(x.dtype)


@acos.specialize(target=NV)
def _(x: f16):
    """The arccosine of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = acos(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = acos(x.to(f64)).to(x.dtype)
    return result
