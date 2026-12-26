from ..._internals.forms import Periodic
from ...compiler.dtypes import BF16
from ._base import (
    CPU,
    F32,
    NV,
    Apple,
    Integer,
    _libm,
    f16,
    f32,
    fp,
    intercepted_by_capture,
    native,
    operation,
    u16,
)
from ._nv_trig_reduced import _nv_trig_reduced
from .abs import abs
from .bitcast import bitcast
from .functions import _nv_sin_cos


@Periodic
@_libm
@native(NV, Apple, method="approx", nvvm={F32: "nv.fast_cos"}, air={F32: "apple.fast_cos"})
@native(NV, nvvm={BF16: "libm.cos"})
@operation
def cos[F: fp](x: F) -> F:
    """Cosine; an infinite argument and a NaN argument give NaN.

    Its `approx` version is for small angles: its absolute error is below 2**-14.7 up to 100 pi.
    """
    intercepted_by_capture("math.cos")


cos.within(f32, precise={NV: 1.52, Apple: 3.5, CPU: 0.85})


@cos.on(NV)
def _(x: f16):
    """NVIDIA's `hcos` (`cuda_fp16.hpp`): the cosine computed in f32 and rounded once, wherever no device function
    is."""
    quadrant, rest = _nv_trig_reduced(x.to(f32))
    rounded = _nv_sin_cos(rest, (quadrant & 3) + 1).to(x.dtype)
    return rounded + 0.00048828125 if bitcast(abs(x), u16) == 0x2B7C else rounded


@cos.on
def _[I: Integer](x: I):
    """The cosine of an integer, in the float of its width, f16 for 16 bits and fewer."""
    return cos(x.to(x.dtype.fp, exact=True))
