"""NVIDIA's bfloat16 functions, the definitions of `cuda_bf16.h` itself.

Each is the header's own function, linked into the kernel that calls it: `cuda_bf16.hexp(x)` is `hexp` of that header,
on an NVIDIA device, and every other target refuses the call by name. `krn.math` takes these for a `bf16` on an NVIDIA
device, so a kernel calls one here only to name the vendor's function itself.
"""

from ..._internals.operation import native, operation
from ...compiler.dtypes import BF16
from ...facts.targets import NV
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.floating import bf16


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hsqrt"})
@operation
def hsqrt(x: bf16) -> bf16:
    """The square root."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hsqrt")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hrsqrt"})
@operation
def hrsqrt(x: bf16) -> bf16:
    """One over the square root."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hrsqrt")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hrcp"})
@operation
def hrcp(x: bf16) -> bf16:
    """One over x."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hrcp")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hexp"})
@operation
def hexp(x: bf16) -> bf16:
    """e**x."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hexp")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hexp2"})
@operation
def hexp2(x: bf16) -> bf16:
    """2**x."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hexp2")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hexp10"})
@operation
def hexp10(x: bf16) -> bf16:
    """10**x."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hexp10")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hlog"})
@operation
def hlog(x: bf16) -> bf16:
    """The natural logarithm."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hlog")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hlog2"})
@operation
def hlog2(x: bf16) -> bf16:
    """The logarithm to the base 2."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hlog2")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hlog10"})
@operation
def hlog10(x: bf16) -> bf16:
    """The logarithm to the base 10."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hlog10")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hsin"})
@operation
def hsin(x: bf16) -> bf16:
    """The sine."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hsin")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hcos"})
@operation
def hcos(x: bf16) -> bf16:
    """The cosine."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hcos")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.htanh"})
@operation
def htanh(x: bf16) -> bf16:
    """The hyperbolic tangent."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.htanh")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.htanh_approx"})
@operation
def htanh_approx(x: bf16) -> bf16:
    """The hyperbolic tangent by the device's approximate instruction."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.htanh_approx")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hceil"})
@operation
def hceil(x: bf16) -> bf16:
    """The least whole number not below x."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hceil")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hfloor"})
@operation
def hfloor(x: bf16) -> bf16:
    """The greatest whole number not above x."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hfloor")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.hrint"})
@operation
def hrint(x: bf16) -> bf16:
    """The nearest whole number, a tie to the even one."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.hrint")


@native(NV, nvvm={BF16: "header.cuda_bf16.__nv_bfloat16.htrunc"})
@operation
def htrunc(x: bf16) -> bf16:
    """The whole part of x."""
    intercepted_by_capture("krn.lang.nv.cuda_bf16.htrunc")
