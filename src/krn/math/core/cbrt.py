from ..._internals.forms import Unary
from ..._internals.operation import operation, specialize
from ...compiler.dtypes import F32
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ...types.numbers.integer import u16
from ._half_settled import _half_settled
from .bitcast import bitcast
from .copysign import copysign
from .exp import exp
from .isfinite import isfinite
from .log import log
from .where import where

# The precise composites of the functions Metal has no precise form of. NVIDIA keeps libdevice's printed rows; Apple
# takes the bodies below, which are plain krn code over exp, log, sqrt, fma and copysign. The rows name f32, since the
# AIR dialect refuses float64 before any row (DIALECT_REFUSED). A subnormal operand reads as zero on Apple, since the
# device flushes float32 subnormals.


@Unary
@_libm
@operation
def cbrt[F: fp](x: F) -> F:
    """The cube root; zero, infinity and NaN return themselves, with their sign.

    Apple: Newton's step for y**3 = |x| from the seed exp(log(|x|) / 3), with the sign of x copied on. Measured on
    apple_m4 on 4,161,410 random float32 bit patterns with normal inputs: at most 1 ulp of the correctly rounded result;
    a subnormal input gives a zero with its sign.
    """
    intercepted_by_capture("math.cbrt")


@specialize(cbrt, Apple, operands=frozenset({F32}))
def _cbrt_apple[F: fp](x: F) -> F:
    a = copysign(x, 1.0)  # |x| that keeps the operand's type
    y = exp(log(a) / 3.0)
    y = y + (a / (y * y) - y) / 3.0
    # a finite a that is not positive is zero (a subnormal is flushed by the multiply, not by copysign), with x's sign
    return copysign(y, x) if a > 0.0 and isfinite(a) else copysign(a * 0.0, x) if isfinite(a) else copysign(a, x)


@cbrt.specialize(target=CPU)
def _(x: f16 | bf16):
    """The cube root of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = cbrt(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else cbrt(x.to(f64)).to(x.dtype)


@cbrt.specialize(target=NV)
def _(x: f16):
    """The cube root of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = cbrt(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = cbrt(x.to(f64)).to(x.dtype)
    return result


@cbrt.specialize(target=Apple)
def _(x: bf16):
    """The cube root of a bf16 on an Apple GPU: the f32 function, rounded once.

    That GPU reads a subnormal as zero, so a subnormal x is read from its bits as a count of 2**-133: its
    cube root is that of half the count, times 2**-44, with the sign of x."""
    word = bitcast(x, u16)
    result = cbrt(x.to(f32)).to(x.dtype)
    if (word & 0x7F80) == 0 and (word & 0x007F) != 0:  # a subnormal x; a branch keeps the other values as they are
        above = (cbrt((word & 0x007F).to(f32) * 0.5) * 5.684341886080802e-14).to(x.dtype)
        result = where(word > 0x8000, -above, above)
    return result
