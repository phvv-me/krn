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
def log1p[F: fp](x: F) -> F:
    """log(1 + x), accurate near zero: -infinity at -1, NaN below -1, and infinity at infinity.

    Apple: fdlibm's log1pf, the reduction of 1 + x to [sqrt(2)/2, sqrt(2)) and the series of 2 atanh, in float32:
    0.55 ulp over a sixteenth of the float32 inputs. A tile keeps Kahan's correction, log(u) / (u - 1) * x with
    u = 1 + x (3.92 ulp on normal inputs), until the bits of a tile can be read.
    """
    intercepted_by_capture("math.log1p")


@log1p.specialize(target=CPU)
def _(x: f16 | bf16):
    """log(1 + x) of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = log1p(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else log1p(x.to(f64)).to(x.dtype)


@log1p.specialize(target=Apple)
def _(x: bf16):
    """log(1 + x) of a bf16 on an Apple GPU: the f32 function, rounded once.

    That GPU reads a subnormal as zero. This function of a subnormal x rounds to x itself, so x is returned as it
    is, by a branch: a select of 2 bf16 values there reads a subnormal one as zero."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:  # a branch, not a select
        result = log1p(x.to(f32)).to(x.dtype)
    return result


@log1p.specialize(target=NV)
def _(x: f16):
    """log(1 + x) of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = log1p(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = log1p(x.to(f64)).to(x.dtype)
    return result
