from ._base import (
    CPU,
    NV,
    Apple,
    Versioned,
    _libm,
    bf16,
    f16,
    f32,
    f64,
    fp,
    intercepted_by_capture,
    kernel,
    operation,
    u16,
)
from ._cos_dd import _cos_dd
from ._half_settled import _half_settled
from ._reduce import _reduce
from ._sin_dd import _sin_dd
from ._two_prod import _two_prod
from .bitcast import bitcast


@kernel
def _div_dd[F: fp](ah: F, al: F, bh: F, bl: F) -> F:
    """(ah + al) / (bh + bl): the leading quotient, corrected by the exact product error of that quotient."""
    q1 = ah / bh
    ph, pl = _two_prod(q1, bh)
    r = ((ah - ph) - pl) + (al - q1 * bl)
    return q1 + r / bh


@kernel
def _tan_composed[F: fp](x: F) -> F:
    """tan(x) for |x| > 2**13 (the guard's composed body): sin over cos, or -cos over sin in the odd quadrants, as a
    double-float quotient."""
    ax = -x if x < 0.0 else x
    n, rh, rl = _reduce(ax)
    sh, sl = _sin_dd(rh, rl)
    ch, cl = _cos_dd(rh, rl)
    res = _div_dd(sh, sl, ch, cl) if (n & 1) == 0 else -_div_dd(ch, cl, sh, sl)
    return -res if x < 0.0 else res


@Versioned
@_libm
@operation
def tan[F: fp](x: F) -> F:
    """Tangent of x in radians, correctly rounded where libm is; an infinite argument and a NaN argument give NaN."""
    intercepted_by_capture("math.tan")


@tan.on(CPU)
def _(x: f16 | bf16):
    """The tangent of a half on a CPU, exact on every code."""
    fast = tan(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else tan(x.to(f64)).to(x.dtype)


@tan.on(Apple)
def _(x: bf16):
    """The tangent of a bf16 on an Apple GPU: the f32 function, rounded once."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:
        result = tan(x.to(f32)).to(x.dtype)
    return result


@tan.on(Apple)
def _(x: f16):
    """The tangent of an f16 on an Apple GPU: the f32 function, rounded once."""
    return tan(x.to(f32)).to(x.dtype)


@tan.on(NV)
def _(x: f16):
    """The tangent of an f16 on an NVIDIA GPU, exact on every code."""
    fast = tan(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):
        result = tan(x.to(f64)).to(x.dtype)
    return result
