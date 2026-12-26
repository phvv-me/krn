from collections.abc import Iterator

from ..errors import Span, TargetError
from ..facts.targets import Feature, Target
from .dtypes import F32, F64, F128, Dtype
from .ir import (
    Expr,
    Kernel,
    slots,
)
from .space import nested
from .validity import children, walk


def expressions(kernel: Kernel) -> Iterator[Expr]:
    """Every expression of a kernel's body, each before the expressions inside it."""
    return (found for statement in walk(kernel.body) for child in children(statement) for found in nested(child))


def flush_rows(kernel: Kernel, target: Target) -> tuple[tuple[str, str, str], ...]:
    """The row of `explain()` for a kernel that computes in f32 on a target whose operations flush its subnormals."""
    if not target.denormal_flushes or all(found.dtype != F32 for found in expressions(kernel)):
        return ()
    return (("subnormals", "read and written as zero in f32", f"{target.arch} flushes them in hardware"),)


def float64_refusal(target: Target, span: Span | None, dtype: Dtype = F64) -> TargetError:
    """The refusal of a float64 value, or of a complex value whose parts are float64 (c128), on a target without 64-bit
    floats, which Apple and Intel GPUs are."""
    use = "c64" if dtype.is_complex else "f32"
    instead = f"use {use}, or run on a CPU or NVIDIA target"
    return TargetError(str(dtype), target.arch, target.no_float64, instead, span=span)


def refuse_float64(kernel: Kernel, target: Target) -> None:
    """Refuse the first float64 parameter, local or value, and the first c128, on a target without 64-bit floats; a
    constant is refused where it is converted, since folding can remove it from the IR."""
    if target.has(Feature.FLOAT64):
        return
    shared = ((ref.type.dtype, kernel.span) for ref in kernel.shared)
    if wide := next((site for site in (*_typed(kernel), *shared) if F64 in (site[0], site[0].part)), None):
        raise float64_refusal(target, wide[1], wide[0])


def refuse_float128(kernel: Kernel, target: Target) -> None:
    """Refuse the first f128 parameter, local or value on a target that does not compute binary128: every one but
    the NVIDIA devices of compute capability 10.0 and later, where CUDA has its FP128 functions."""
    if target.has(Feature.FLOAT128):
        return
    if wide := next((site for site in _typed(kernel) if F128 in (site[0], site[0].part)), None):
        raise float128_refusal(target, wide[1])


def _typed(kernel: Kernel) -> Iterator[tuple[Dtype, Span | None]]:
    """The type and the place of each value, local and parameter of a kernel."""
    yield from ((found.dtype, found.span) for found in expressions(kernel))
    yield from ((var.dtype, var.span) for var in (*kernel.locals, *kernel.tiles))
    yield from ((slot.dtype, kernel.span) for name, kind in kernel.abi for slot in slots(name, kind))


def float128_refusal(target: Target, span: Span | None) -> TargetError:
    """The refusal of an f128 value on a target that does not compute binary128."""
    reason = "binary128 is computed only by an NVIDIA device of compute capability 10.0 or later"
    return TargetError("f128", target.arch, reason, "use f64, or run on such a device", span=span)
