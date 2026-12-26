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
    intercepted_by_capture,
    native,
    operation,
    u16,
    u64,
)
from ._half_exact import _half_exact
from ._half_settled import _half_settled
from .bitcast import bitcast
from .functions import _half_log2_scaled


@Versioned
@_libm
@native(NV, nvvm={F16: "libm.log2", BF16: "libm.log2"})
@native(NV, AMD, method="approx", nvvm={F32: "nv.fast_log2"}, amdgpu={F32: "amd.fast_log2"})
@operation
def log2[F: fp](x: F) -> F:
    """Base-two logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives
    infinity."""
    intercepted_by_capture("math.log2")


log2.within(f32, approx={Apple: 3}, precise={NV: 0.94, Apple: 3, CPU: 0.76})


@log2.on
def _(x: f16 | bf16):
    """The base-two logarithm of a half on a device with no function for the type."""
    return _half_log2_scaled(x, u64(4611686018427387904))


@log2.on(CPU)
def _(x: f16 | bf16):
    """The base-two logarithm of a half on a CPU, exact on every code."""
    return _half_exact(x, function=log2)


@log2.on(Apple)
def _(x: bf16):
    """The base-two logarithm of a bf16 on an Apple GPU, which has no f64 and reads a subnormal as zero."""
    fast = log2(x.to(f32))
    settled = (bitcast(x, u16) & 0x7F80) != 0 and _half_settled(fast, x)
    return fast.to(x.dtype) if settled else _half_log2_scaled(x, u64(4611686018427387904))
