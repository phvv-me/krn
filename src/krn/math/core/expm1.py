from ... import math
from ..._internals.forms import Versioned
from ..._internals.operation import Container, add_row, operation
from ...compiler.dtypes import F32
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...types import f32, i32
from ...types.numbers.floating import bf16, f16, f64, fp
from ...types.numbers.integer import u16
from ._half_settled import _half_settled
from ._two_to import _two_to
from .abs import abs
from .bitcast import bitcast
from .exp import exp
from .isfinite import isfinite
from .log import log
from .where import where

# the approximate f32 version: x NEAR_TERMS(x) below CUT, fitted to expm1(x) / x by relative least squares, lowest
# power first
CUT = 0.5
NEAR_TERMS = (
    1.0,
    0.5000000596046448,
    0.16666662693023682,
    0.041665323078632355,
    0.008333698846399784,
    0.0013997218338772655,
    0.00019823966431431472,
)


@Versioned
@_libm
@operation
def expm1[F: fp](x: F) -> F:
    """e**x - 1, accurate near zero: -1 for an argument of -inf, and infinity when e**x overflows.

    Apple, scalar and Vector or Tensor forms: fdlibm's expm1f (FreeBSD s_expm1f.c, float only). Measured on apple_m4,
    exhaustive over every finite float32 input with a normal result: 0.813 ulp worst, at x = 0.3628464639186859 (bits
    0x3eb9c703). An argument below -40 gives -1, and one at or above 88.72283935546875 gives infinity.
    Apple, tile forms: Kahan's correction, (e**x - 1) / log(e**x) * x, measured at 4.56 ulp on normal inputs; the tile
    printer does not yet lower the nested kernel calls and locals of the fdlibm form, so tiles keep this body.
    A subnormal input returns itself.
    """
    intercepted_by_capture("math.expm1")


@add_row(expm1, Apple, operands=frozenset({F32}), kinds=frozenset({Container.SCALAR, Container.TENSOR}))
def _expm1_apple_fdlibm[F: fp](x: F) -> F:
    z = where(isfinite(x), where(x < -40.0, -40.0, where(x >= 88.72283935546875, 88.0, x)), 0.0)
    ax = abs(z)
    mid = ax > 0.3465735912322998
    near = ax < 1.0397207736968994
    pos_band = mid & near & (z >= 0.0)
    neg_band = mid & near & (z < 0.0)
    kw = (1.4426950216e00 * z + where(z < 0.0, -0.5, 0.5)).to(i32)
    tw = kw.to(f32)
    k = where(pos_band, 1, where(neg_band, -1, where(mid, kw, 0)))
    hi = where(
        pos_band,
        z - 6.9313812256e-01,
        where(neg_band, z + 6.9313812256e-01, where(mid, z - tw * 6.9313812256e-01, z)),
    )
    lo = where(pos_band, 9.0580006145e-06, where(neg_band, -9.0580006145e-06, where(mid, tw * 9.0580006145e-06, 0.0)))
    xr = where(mid, hi - lo, z)
    c = where(mid, (hi - xr) - lo, 0.0)
    hfx = 0.5 * xr
    hxs = xr * hfx
    r1 = 1.0 + hxs * (-3.3333212137e-2 + hxs * 1.5807170421e-3)
    t = 3.0 - r1 * hfx
    e = hxs * ((r1 - t) / (6.0 - xr * t))
    out_k0 = xr - (xr * e - hxs)
    e1 = (xr * (e - c) - c) - hxs
    out_m1 = 0.5 * (xr - e1) - 0.5
    out_p1 = where(xr < -0.25, -2.0 * (e1 - (xr + 0.5)), 1.0 + 2.0 * (xr - e1))
    kc = where(k < -126, -126, where(k > 127, 127, k))
    twopk = _two_to(kc)
    y_big = (1.0 - (e1 - xr)) * twopk * where(k == 128, 2.0, 1.0) - 1.0
    kcs = where(k < 0, 0, where(k > 31, 31, k))
    t_small = 1.0 - _two_to(-kcs)
    y_small = (t_small - (e1 - xr)) * twopk
    kch = where(k < 0, 0, where(k > 127, 127, k))
    t_hi = _two_to(-kch)
    y_hi = ((xr - (e1 + t_hi)) + 1.0) * twopk
    core = where(k == -1, out_m1, out_k0)
    core = where(k == 1, out_p1, core)
    core = where((k <= -2) | (k > 56), y_big, core)
    core = where((k >= 2) & (k < 23), y_small, core)
    core = where((k >= 23) & (k <= 56), y_hi, core)
    out = where(isfinite(x), core, x + x)
    out = where(out > 3.4028234663852886e38, 3.4028234663852886e38, out)
    out = where(abs(x) < 2.98023223876953125e-08, x, out)
    out = where(x >= 88.72283935546875, (core + 3.4028234663852886e38) * 2.0, out)
    return where(x < -40.0, -1.0, out)


@add_row(expm1, Apple, operands=frozenset({F32}), kinds=frozenset({Container.TILE}))
def _expm1_apple[F: fp](x: F) -> F:
    u = exp(x)
    scaled = (u - 1.0) / log(u) * x  # named before the conditional: the logarithm is statements on this device
    value = u - 1.0 if x >= 1.0 or u == 0.0 else scaled
    return x if u == 1.0 else value if isfinite(u) else u


@expm1.on(CPU)
def _(x: f16 | bf16):
    """e**x - 1 of a half on a CPU, exact on every code.

    It is the f32 function, and the f64 one where f32 cannot settle the rounding (`_half_settled`)."""
    fast = expm1(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else expm1(x.to(f64)).to(x.dtype)


@expm1.on(Apple)
def _(x: bf16):
    """e**x - 1 of a bf16 on an Apple GPU: the f32 function, rounded once.

    That GPU reads a subnormal as zero. This function of a subnormal x rounds to x itself, so x is returned as it
    is, by a branch: a select of 2 bf16 values there reads a subnormal one as zero."""
    result = x
    if (bitcast(x, u16) & 0x7F80) != 0:  # a branch, not a select
        result = expm1(x.to(f32)).to(x.dtype)
    return result


@expm1.on(NV)
def _(x: f16):
    """e**x - 1 of an f16 on an NVIDIA GPU, exact on every code.

    The CUDA headers define no half function for it. It is the f32 function, and the f64 one where f32 cannot
    settle the rounding (`_half_settled`)."""
    fast = expm1(x.to(f32))
    result = fast.to(x.dtype)
    if not _half_settled(fast, x):  # a branch: the f64 function runs for few values
        result = expm1(x.to(f64)).to(x.dtype)
    return result


@expm1.on(Apple, method="approx")
def _(x: f32):
    """The approximate e**x - 1 of an f32 on an Apple GPU: a polynomial near zero, exp past it.

    x NEAR_TERMS(x) below CUT, and exp(x) - 1 with the precise exponential beyond, which keeps the far side within
    4 units of the result. Within 1.2e-7 relative on [-20, 20] in a float32 simulation."""
    near = x * math.polyval(x, NEAR_TERMS)
    far = math.exp(x, method="precise") - 1.0
    return near if math.abs(x) < CUT else far
