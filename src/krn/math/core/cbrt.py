from ..._internals.forms import RealVersioned
from ._base import AMD, CPU, NV, Apple, _libm, bf16, f16, f32, fp, intercepted_by_capture, operation, u16
from ._half_exact import _half_exact
from .abs import abs
from .bitcast import bitcast
from .copysign import copysign
from .exp import exp
from .exp2 import exp2
from .isfinite import isfinite
from .log import log
from .log2 import log2

THIRD = 0.3333333333333333


@RealVersioned
@_libm
@operation
def cbrt[F: fp](x: F) -> F:
    """The cube root; zero, infinity and NaN return themselves, with their sign."""
    intercepted_by_capture("math.cbrt")


cbrt.within(f32, approx={NV: 31.6, Apple: 31}, precise={NV: 1.01, Apple: 0.75, CPU: 0.96})


@cbrt.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate cube root on a GPU: 2 to a third of the logarithm of |x|, with the sign of x."""
    return copysign(exp2(log2(abs(x)) * THIRD), x)


@cbrt.on(Apple)
def _cbrt_apple(x: f32):
    a = copysign(x, 1.0)
    y = exp(log(a) / 3.0)
    y = y + (a / (y * y) - y) / 3.0
    return copysign(y, x) if a > 0.0 and isfinite(a) else copysign(a * 0.0, x) if isfinite(a) else copysign(a, x)


@cbrt.on(CPU)
def _(x: f16 | bf16):
    """The cube root of a half on a CPU, exact on every code."""
    return _half_exact(x, function=cbrt)


@cbrt.on(NV)
def _(x: f16):
    """The cube root of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=cbrt)


@cbrt.on(Apple)
def _(x: bf16):
    """The cube root of a bf16 on an Apple GPU: the f32 function, rounded once."""
    word = bitcast(x, u16)
    result = cbrt(x.to(f32)).to(x.dtype)
    if (word & 0x7F80) == 0 and (word & 0x007F) != 0:
        above = (cbrt((word & 0x007F).to(f32) * 0.5) * 5.684341886080802e-14).to(x.dtype)
        result = -above if word > 0x8000 else above
    return result
