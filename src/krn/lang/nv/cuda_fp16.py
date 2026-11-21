"""NVIDIA's half precision functions, the definitions of `cuda_fp16.h` itself.

Each is the header's own function, linked into the kernel that calls it: `cuda_fp16.hexp(x)` is `hexp` of that header,
on an NVIDIA device, and every other target refuses the call by name. `krn.math` takes these for a `f16` on an NVIDIA
device, so a kernel calls one here only to name the vendor's function itself.
"""

from ..._internals.operation import native, operation
from ...compiler.dtypes import F16
from ...facts.targets import NV
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.floating import f16


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hsqrt"})
@operation
def hsqrt(x: f16) -> f16:
    """The square root."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hsqrt")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hrsqrt"})
@operation
def hrsqrt(x: f16) -> f16:
    """One over the square root."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hrsqrt")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hrcp"})
@operation
def hrcp(x: f16) -> f16:
    """One over x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hrcp")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hexp"})
@operation
def hexp(x: f16) -> f16:
    """e**x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hexp")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hexp2"})
@operation
def hexp2(x: f16) -> f16:
    """2**x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hexp2")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hexp10"})
@operation
def hexp10(x: f16) -> f16:
    """10**x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hexp10")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hlog"})
@operation
def hlog(x: f16) -> f16:
    """The natural logarithm."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hlog")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hlog2"})
@operation
def hlog2(x: f16) -> f16:
    """The logarithm to the base 2."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hlog2")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hlog10"})
@operation
def hlog10(x: f16) -> f16:
    """The logarithm to the base 10."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hlog10")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hsin"})
@operation
def hsin(x: f16) -> f16:
    """The sine."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hsin")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hcos"})
@operation
def hcos(x: f16) -> f16:
    """The cosine."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hcos")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.htanh"})
@operation
def htanh(x: f16) -> f16:
    """The hyperbolic tangent."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.htanh")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.htanh_approx"})
@operation
def htanh_approx(x: f16) -> f16:
    """The hyperbolic tangent by the device's approximate instruction."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.htanh_approx")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hceil"})
@operation
def hceil(x: f16) -> f16:
    """The least whole number not below x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hceil")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hfloor"})
@operation
def hfloor(x: f16) -> f16:
    """The greatest whole number not above x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hfloor")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hrint"})
@operation
def hrint(x: f16) -> f16:
    """The nearest whole number, a tie to the even one."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hrint")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.htrunc"})
@operation
def htrunc(x: f16) -> f16:
    """The whole part of x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.htrunc")
