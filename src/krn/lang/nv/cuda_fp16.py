"""The functions of `cuda_fp16.h` for both halves, since `cuda_bf16.h` names its own alike."""

from ..._internals.operation import native, operation
from ...compiler.dtypes import BF16, F16
from ...facts.targets import NV
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.floating import bf16, f16


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hsqrt", BF16: "header.cuda_bf16.__nv_bfloat16.hsqrt"})
@operation
def hsqrt[F: f16 | bf16](x: F) -> F:
    """The square root."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hsqrt")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hrsqrt", BF16: "header.cuda_bf16.__nv_bfloat16.hrsqrt"})
@operation
def hrsqrt[F: f16 | bf16](x: F) -> F:
    """One over the square root."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hrsqrt")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hrcp", BF16: "header.cuda_bf16.__nv_bfloat16.hrcp"})
@operation
def hrcp[F: f16 | bf16](x: F) -> F:
    """One over x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hrcp")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hexp", BF16: "header.cuda_bf16.__nv_bfloat16.hexp"})
@operation
def hexp[F: f16 | bf16](x: F) -> F:
    """e**x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hexp")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hexp2", BF16: "header.cuda_bf16.__nv_bfloat16.hexp2"})
@operation
def hexp2[F: f16 | bf16](x: F) -> F:
    """2**x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hexp2")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hexp10", BF16: "header.cuda_bf16.__nv_bfloat16.hexp10"})
@operation
def hexp10[F: f16 | bf16](x: F) -> F:
    """10**x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hexp10")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hlog", BF16: "header.cuda_bf16.__nv_bfloat16.hlog"})
@operation
def hlog[F: f16 | bf16](x: F) -> F:
    """The natural logarithm."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hlog")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hlog2", BF16: "header.cuda_bf16.__nv_bfloat16.hlog2"})
@operation
def hlog2[F: f16 | bf16](x: F) -> F:
    """The logarithm to the base 2."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hlog2")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hlog10", BF16: "header.cuda_bf16.__nv_bfloat16.hlog10"})
@operation
def hlog10[F: f16 | bf16](x: F) -> F:
    """The logarithm to the base 10."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hlog10")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hsin", BF16: "header.cuda_bf16.__nv_bfloat16.hsin"})
@operation
def hsin[F: f16 | bf16](x: F) -> F:
    """The sine."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hsin")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hcos", BF16: "header.cuda_bf16.__nv_bfloat16.hcos"})
@operation
def hcos[F: f16 | bf16](x: F) -> F:
    """The cosine."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hcos")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.htanh", BF16: "header.cuda_bf16.__nv_bfloat16.htanh"})
@operation
def htanh[F: f16 | bf16](x: F) -> F:
    """The hyperbolic tangent."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.htanh")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.htanh_approx", BF16: "header.cuda_bf16.__nv_bfloat16.htanh_approx"})
@operation
def htanh_approx[F: f16 | bf16](x: F) -> F:
    """The hyperbolic tangent by the device's approximate instruction."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.htanh_approx")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hceil", BF16: "header.cuda_bf16.__nv_bfloat16.hceil"})
@operation
def hceil[F: f16 | bf16](x: F) -> F:
    """The least whole number not below x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hceil")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hfloor", BF16: "header.cuda_bf16.__nv_bfloat16.hfloor"})
@operation
def hfloor[F: f16 | bf16](x: F) -> F:
    """The greatest whole number not above x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hfloor")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.hrint", BF16: "header.cuda_bf16.__nv_bfloat16.hrint"})
@operation
def hrint[F: f16 | bf16](x: F) -> F:
    """The nearest whole number, a tie to the even one."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.hrint")


@native(NV, nvvm={F16: "header.cuda_fp16.__half.htrunc", BF16: "header.cuda_bf16.__nv_bfloat16.htrunc"})
@operation
def htrunc[F: f16 | bf16](x: F) -> F:
    """The whole part of x."""
    intercepted_by_capture("krn.lang.nv.cuda_fp16.htrunc")
