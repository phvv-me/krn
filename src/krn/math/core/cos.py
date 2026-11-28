from ..._internals.operation import Container, add_row
from ...compiler.contract import Reproducibility
from ...compiler.dtypes import BF16, F32
from ._base import (
    NV,
    Apple,
    Integer,
    Versioned,
    _libm,
    bf16,
    f16,
    f32,
    fp,
    intercepted_by_capture,
    kernel,
    native,
    operation,
    u16,
)
from ._cos_dd import _cos_dd
from ._native_row import _native_row
from ._nv_sin_cos import _nv_sin_cos
from ._nv_trig_reduced import _nv_trig_reduced
from ._reduce import _reduce
from ._sin_dd import _sin_dd
from .abs import abs
from .bitcast import bitcast


@kernel
def _cos_composed[F: fp](x: F) -> F:
    """cos(x) for |x| > 2**13 (the guard's composed body)."""
    ax = -x if x < 0.0 else x
    n, rh, rl = _reduce(ax)
    sh, _ = _sin_dd(rh, rl)
    ch, _ = _cos_dd(rh, rl)
    return ch if n == 0 else -sh if n == 1 else -ch if n == 2 else sh


@Versioned
@_libm
@native(NV, nvvm={BF16: "libm.cos"})
@operation
def cos[F: fp](x: F) -> F:
    """Cosine; an infinite argument and a NaN argument give NaN."""
    intercepted_by_capture("math.cos")


@add_row(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.NATIVE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@add_row(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.REPEATABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@add_row(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.PORTABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
def _cos_apple[F: fp](x: F) -> F:
    return _cos_composed(x) if (abs(x) > 8192.0) & (abs(x) <= 3.4028234663852886e38) else _native_row(x)


@cos.on(NV)
def _(x: f16):
    """NVIDIA's `hcos` (`cuda_fp16.hpp`): the cosine computed in f32 and rounded once, wherever no device function
    is."""
    quadrant, rest = _nv_trig_reduced(x.to(f32))
    rounded = _nv_sin_cos(rest, (quadrant & 3) + 1).to(x.dtype)
    return rounded + 0.00048828125 if bitcast(abs(x), u16) == 0x2B7C else rounded


@cos.on
def _(x: f16 | bf16):
    """The cosine of a half through f32, rounded once, where its device has no half function of its own."""
    return cos(x.to(f32)).to(x.dtype)


@cos.on
def _[I: Integer](x: I):
    """The cosine of an integer, in the float of its width, f16 for 16 bits and fewer."""
    return cos(x.to(x.dtype.fp, exact=True))
