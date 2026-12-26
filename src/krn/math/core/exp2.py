from ...compiler.dtypes import BF16
from ._base import (
    AMD,
    CPU,
    F16,
    F32,
    NV,
    Apple,
    Versioned,
    _libm,
    bf16,
    f16,
    f32,
    fp,
    i32,
    intercepted_by_capture,
    native,
    operation,
    u64,
)
from ._half_exact import _half_exact
from ._half_exp2_scaled import _half_exp2_scaled
from ._half_settled import _half_settled


@Versioned
@_libm
@native(NV, nvvm={F16: "libm.exp2", BF16: "libm.exp2"})
@native(
    NV,
    AMD,
    method="approx",
    nvvm={F16: "libm.exp2", BF16: "libm.exp2", F32: "nv.fast_exp2"},
    amdgpu={F32: "amd.fast_exp2"},
)
@operation
def exp2[F: fp](x: F) -> F:
    """IEEE base-two exponential; overflow returns infinity, never an exception."""
    intercepted_by_capture("math.exp2")


exp2.within(f32, approx={NV: 2.1, Apple: 1.6, AMD: 1}, precise={NV: 2.1, Apple: 1.6, CPU: 0.53})


@exp2.on
def _(x: f16 | bf16):
    """2**x of a half on a device with no function for the type, on the integers of its bits."""
    return _half_exp2_scaled(x, u64(1), i32(0))


@exp2.on(CPU)
def _(x: f16 | bf16):
    """2**x of a half on a CPU, exact on every code."""
    return _half_exact(x, function=exp2)


@exp2.on(Apple)
def _(x: bf16):
    """2**x of a bf16 on an Apple GPU, which has no f64."""
    fast = exp2(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else _half_exp2_scaled(x, u64(1), i32(0))
