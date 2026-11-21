from ..._internals.forms import Unary
from ..._internals.operation import operation, specialize
from ...compiler.dtypes import F32
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ._erf_middle import _erf_middle
from ._erf_near import _erf_near
from ._erfc_tail import _erfc_tail
from ._half_settled import _half_settled
from .copysign import copysign


@Unary
@_libm
@operation
def erf[F: fp](x: F) -> F:
    """The error function, 2 / sqrt(pi) times the integral of e**-t**2 from 0 to x; erf(NaN) is NaN.

    Apple: fdlibm's s_erf.c, its rational approximations on [0, 0.84375), [0.84375, 1.25) and [1.25, inf), each odd in
    x. Measured on apple_m4 over every float32 input: 1.68 ulp on normal inputs; a subnormal input reads as zero.
    """
    intercepted_by_capture("math.erf")


@specialize(erf, Apple, operands=frozenset({F32}))
def _erf_apple[F: fp](x: F) -> F:
    ax = copysign(x, 1.0)
    small = ax * (1.0 + _erf_near(ax))
    middle = _erf_middle(ax) + 8.45062911510467529297e-01
    tail = (_erfc_tail(ax) - 1.0) * -1.0
    magnitude = small if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else copysign(magnitude, x)


@erf.specialize(target=CPU)
def _(x: f16 | bf16):
    """The error function of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = erf(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else erf(x.to(f64)).to(x.dtype)


@erf.specialize(target=NV)
def _(x: f16):
    """The error function of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = erf(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = erf(x.to(f64)).to(x.dtype)
    return result
