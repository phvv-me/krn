from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import add_row, operation
from ...compiler.dtypes import F32
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, f64, fp
from ._erf_middle import _erf_middle
from ._erf_near import _erf_near
from ._erfc_tail import _erfc_tail
from ._half_settled import _half_settled
from .abs import abs
from .constants import ERF_NEAR, ERF_NEAR_TERMS
from .copysign import copysign

# least squares fits on Chebyshev nodes against scipy's float64 erf, lowest power first
EDGE = 3.92
FAR_TERMS = (
    -1.128566026687622,
    -0.6356242895126343,
    -0.10509628057479858,
    0.022247470915317535,
    -0.0024269798304885626,
    -0.0002851348544936627,
    0.0001769308146322146,
    -3.4488519304431975e-05,
    3.3904905194503954e-06,
    -1.4015996896432625e-07,
)


@RealVersioned
@_libm
@operation
def erf[F: fp](x: F) -> F:
    """The error function, 2 / sqrt(pi) times the integral of e**-t**2 from 0 to x; erf(NaN) is NaN.

    Apple: fdlibm's s_erf.c, its rational approximations on [0, 0.84375), [0.84375, 1.25) and [1.25, inf), each odd in
    x. Measured on apple_m4 over every float32 input: 1.68 ulp on normal inputs; a subnormal input reads as zero.
    """
    intercepted_by_capture("math.erf")


# over every normal f32 below 4 (erf is 1 past 3.92) on the M4 Pro, 2026-11-27: the approximate version 2.471 units at
# x = 0.4728, the precise one 1.677 at x = 0.0542
erf.within(f32, approx={Apple: 2.5}, precise={Apple: 1.68})


@erf.on(Apple, method="approx")
def _(x: f32):
    """The approximate erf of an f32 on an Apple GPU, with no division and no branch.

    It is x ERF_NEAR_TERMS(x²) below ERF_NEAR, and 1 - exp(t FAR_TERMS(t)) from there with t held at EDGE (past it
    erf rounds to 1), the sign of x copied on. A NaN fails the comparison and is its own x ERF_NEAR_TERMS(x²)."""
    size = abs(x)
    near = x * math.polyval(x * x, ERF_NEAR_TERMS)
    held = math.fmin(size, EDGE)
    far = math.copysign(1.0 - math.exp(held * math.polyval(held, FAR_TERMS)), x)
    return far if size >= ERF_NEAR else near


@add_row(erf, Apple, operands=frozenset({F32}))
def _erf_apple[F: fp](x: F) -> F:
    ax = copysign(x, 1.0)
    small = ax * (1.0 + _erf_near(ax))
    middle = _erf_middle(ax) + 8.45062911510467529297e-01
    tail = (_erfc_tail(ax) - 1.0) * -1.0
    magnitude = small if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else copysign(magnitude, x)


@erf.on(CPU)
def _(x: f16 | bf16):
    """The error function of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = erf(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else erf(x.to(f64)).to(x.dtype)


@erf.on(NV)
def _(x: f16):
    """The error function of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = erf(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = erf(x.to(f64)).to(x.dtype)
    return result
