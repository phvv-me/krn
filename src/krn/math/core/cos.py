from ..._internals.forms import Versioned
from ..._internals.operation import Container, native, operation, specialize
from ...compiler.contract import Reproducibility
from ...compiler.dtypes import BF16, F32
from ...facts.targets import NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.kernel import kernel
from ...frontend.scopes import libm as _libm
from ...types.numbers.floating import bf16, f16, f32, fp
from ...types.numbers.integer import Integer, u16
from ._cos_dd import _cos_dd
from ._native_row import _native_row
from ._nv_sin_cos import _nv_sin_cos
from ._nv_trig_reduced import _nv_trig_reduced
from ._reduce import _reduce
from ._sin_dd import _sin_dd
from .abs import abs
from .bitcast import bitcast
from .where import where


@kernel
def _cos_composed[F: fp](x: F) -> F:
    """cos(x) for |x| > 2**13 (the guard's composed body)."""
    ax = where(x < 0.0, -x, x)
    n, rh, rl = _reduce(ax)
    sh, _ = _sin_dd(rh, rl)
    ch, _ = _cos_dd(rh, rl)
    return where(n == 0, ch, where(n == 1, -sh, where(n == 2, -ch, sh)))


@Versioned
@_libm
@native(NV, nvvm={BF16: "libm.cos"})  # `hcos` of cuda_bf16.hpp: the f32 cosine, rounded once
@operation
def cos[F: fp](x: F) -> F:
    """Cosine; an infinite argument and a NaN argument give NaN.

    Measured on apple_m4, exhaustive over both signs from 2**13 up to the largest finite f32: the composed body, 0.972
    ULP worst, at x = 2.3764891051994644e18 (bits 0x5e03ebf1). Below 2**13 the precise row, sampled at 2.54 ULP worst
    (no exhaustive figure yet). On apple_m4 a float32 call emits the subnormal-flush PrecisionWarning, as atan and sinpi
    do: the composed body's own arithmetic is the reason, and its inputs above 2**13 are never subnormal.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (cos needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.cos")


@specialize(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.NATIVE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.REPEATABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.PORTABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
def _cos_apple[F: fp](x: F) -> F:
    return where((abs(x) > 8192.0) & (abs(x) <= 3.4028234663852886e38), _cos_composed(x), _native_row(x))


@cos.specialize(target=NV)
def _(x: f16):
    """NVIDIA's `hcos` (`cuda_fp16.hpp`): the cosine computed in f32 and rounded once, wherever no device function is.

    The header adds one unit to the result at the one operand, of either sign, where that route rounds the other
    way, so the result is the rounding of the exact cosine."""
    quadrant, rest = _nv_trig_reduced(x.to(f32))
    rounded = _nv_sin_cos(rest, (quadrant & 3) + 1).to(x.dtype)
    return where(bitcast(abs(x), u16) == 0x2B7C, rounded + 0.00048828125, rounded)


@cos.specialize
def _(x: f16 | bf16):
    """The cosine of a half through f32, rounded once, where its device has no half function of its own.

    Within one place of the exact value on the devices measured. It is the route the CUDA headers take for their
    half functions, and the fastest one measured: a form on the integers of the bits takes 4 to 20 times as long."""
    return cos(x.to(f32)).to(x.dtype)


@cos.specialize
def _[I: Integer](x: I):
    """The cosine of an integer, in the float of its width, f16 for 16 bits and fewer.

    A value that float does not hold exactly raises OverflowError in the kernel; `x.to(T.f64)` asks for a wider one."""
    return cos(x.to(x.dtype.fp, exact=True))
