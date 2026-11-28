from ._base import CPU, NV, Apple, Versioned, _libm, bf16, f16, f32, f64, fp, intercepted_by_capture, operation, u16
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


@log1p.on(CPU)
def _(x: f16 | bf16):
    """log(1 + x) of a half on a CPU, exact on every code."""
    fast = log1p(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else log1p(x.to(f64)).to(x.dtype)


@log1p.on(Apple)
def _(x: bf16):
    """log(1 + x) of a bf16 on an Apple GPU: the f32 function, rounded once."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:
        result = log1p(x.to(f32)).to(x.dtype)
    return result


@log1p.on(NV)
def _(x: f16):
    """log(1 + x) of an f16 on an NVIDIA GPU, exact on every code."""
    fast = log1p(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = log1p(x.to(f64)).to(x.dtype)
    return result
