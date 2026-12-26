from collections.abc import Iterable, Iterator

from ..errors import SettingError, Span, TargetError
from ..facts.opacity import opaque_for
from ..facts.portability import PORTABLE, Portable
from ..facts.targets import Feature, Target
from ..runtime.settings import current_settings
from .contract import Invariance, Reproducibility
from .dtypes import F32, F64, F128, U1, Dtype
from .invariance import INVARIANT, NONE
from .ir import (
    APPROXIMATE,
    LIBM_PREFIX,
    Accumulate,
    Atomic,
    Binary,
    Cast,
    Expr,
    Fn,
    Intrinsic,
    Kernel,
    Math,
    Op,
    Reduce,
    Reduction,
    Unary,
    slots,
)
from .space import nested
from .validity import children, walk

_OPERATIONS = {
    Op.ADD: "add",
    Op.SUB: "sub",
    Op.MUL: "mul",
    Op.DIV: "div",
    Op.LT: "compare",
    Op.LE: "compare",
    Op.GT: "compare",
    Op.GE: "compare",
    Op.EQ: "compare",
    Op.NE: "compare",
}
_REDUCTIONS = {
    Reduction.SUM: ("add",),
    Reduction.PROD: ("mul",),
    Reduction.MAX: ("compare",),
    Reduction.MIN: ("compare",),
}
_ROUTINE_ORDER = (Reduction.SUM, Reduction.PROD)
_INTEGER_FUNCTIONS = frozenset({Fn.ABS, Fn.MAXIMUM, Fn.MINIMUM})
ZERO_SIGN_ATOMICS = frozenset({"atomic max", "atomic min"})
ZERO_SIGN = (
    "the sign of zero is unspecified: NVIDIA's float atomic max and min may keep +0 or -0 for equal zeros, where the "
    "krn orders +0 above -0, so a device run can differ in that sign only"
)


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


def check(kernel: Kernel, target: Target) -> None:
    check_invariance(kernel, target)
    numerics = current_settings().numerics
    if numerics.reproducibility is Reproducibility.PORTABLE:
        check_portable(kernel, numerics.portable)


def check_portable(kernel: Kernel, portable: Portable | None) -> None:
    """Refuse the first operation of the kernel that a named target cannot repeat bit for bit, naming the operation, the
    dtype, the target and the reason. Integer operations are exact on every target, so only their target is checked."""
    if portable is None:
        raise SettingError("numerics.portable", "None", "a krn.Portable naming targets and float dtypes")
    names = ", ".join(portable.targets)
    for name, dtype, span in _uses(kernel):
        if portable.operations is not None and name not in portable.operations:
            raise TargetError(
                f"{name} under krn.Portable",
                names,
                f"krn.Portable(operations=...) does not name {name}",
                "name the operation in operations, or drop it from the kernel",
                span=span,
            )
        if dtype.is_float and dtype not in portable.float_types:
            raise TargetError(
                f"{name} on {dtype}",
                names,
                f"{dtype} is not among the portable dtypes {_names(portable.float_types)}",
                "name the dtype in krn.Portable(dtypes=...)",
                span=span,
            )
        for arch in portable.targets:
            if found := _refusal(name, dtype, Target.of(arch)):
                feature, reason = found
                raise TargetError(
                    feature,
                    arch,
                    reason,
                    "drop the operation, request reproducibility=native, or name only targets that repeat it in "
                    "krn.Portable",
                    span=span,
                )


def check_invariance(kernel: Kernel, target: Target) -> None:
    """Refuse the first operation of the kernel that cannot keep a requested invariance, naming the flags it lacks."""
    requested = current_settings().numerics.invariance
    for name, claim, span in _claims(kernel):
        if missing := requested & ~claim:
            raise TargetError(
                f"{name} under invariance={_flags(missing)}",
                target.arch,
                f"{name} keeps {_flags(claim)}, so its bits can change under {_flags(missing)}",
                "drop the flag from numerics.invariance, or use operations that keep it (sums gain it with the "
                "canonical reduction order of #reduce-canonical)",
                span=span,
            )


def _claims(kernel: Kernel) -> Iterator[tuple[str, Invariance, Span]]:
    """Each operation of the kernel that computes bits: its name, the invariances it claims and where it is written.
    Index intrinsics and other exact reads are not operations; approximate calls and atomics claim none."""
    for statement in walk(kernel.body):
        if isinstance(statement, Accumulate):
            yield "matrix accumulate", NONE, statement.span
    for found in expressions(kernel):
        match found:
            case Binary(op=op) | Unary(op=op) | Reduce(op=op):
                yield op.name.lower(), INVARIANT.get(op, NONE), found.span
            case Math(fn=fn):
                yield fn.name.lower(), INVARIANT.get(fn, NONE), found.span
            case Intrinsic(name=name) if name.startswith(APPROXIMATE):
                yield name, NONE, found.span
            case Intrinsic(name=name) if name.startswith(LIBM_PREFIX):
                yield name.removeprefix(LIBM_PREFIX), NONE, found.span
            case Atomic(op=op):
                yield f"atomic {op}", NONE, found.span


def _flags(flags: Invariance) -> str:
    return "|".join(name.lower() for name, flag in Invariance.__members__.items() if flag in flags) or "no invariance"


def _uses(kernel: Kernel) -> Iterator[tuple[str, Dtype, Span]]:
    """Each operation the kernel computes with its number type and span: the matrix accumulations, then expressions."""
    for statement in walk(kernel.body):
        if isinstance(statement, Accumulate):
            yield "accumulate", statement.acc.dtype, statement.span
    for found in expressions(kernel):
        for name, dtype in _operations(found):
            yield name, dtype, found.span


def _operations(found: Expr) -> tuple[tuple[str, Dtype], ...]:
    """The operations one expression performs, each with the number type it computes in. Booleans and Python numbers
    compute nothing on the device."""
    match found:
        case Binary(op=op, lhs=lhs, rhs=rhs):
            operand = lhs.dtype if _number(lhs.dtype) else rhs.dtype
            if operand == U1 or not _number(operand):
                return ()
            return _named(_binary(op, operand), operand)
        case Unary(op=op, operand=operand):
            if operand.dtype == U1 or not _number(operand.dtype):
                return ()
            return _named("integer" if operand.dtype.is_int else op.value, operand.dtype)
        case Math(fn=fn):
            return _named("integer" if found.dtype.is_int and fn in _INTEGER_FUNCTIONS else fn.value, found.dtype)
        case Reduce(op=op, acc=acc):
            return _reduce(op, acc)
        case Cast(operand=operand):
            return tuple(_conversion(dtype) for dtype in (operand.dtype, found.dtype) if _number(dtype))
        case Atomic(op=op) if found.dtype.is_float:
            return ((f"atomic {op}", found.dtype),)
        case Intrinsic(name=name) if name.startswith(APPROXIMATE):
            return _named(name, found.dtype)
        case Intrinsic(name=name) if name.startswith(LIBM_PREFIX):
            return _named(name.removeprefix(LIBM_PREFIX), found.dtype)
        case Intrinsic(name="ldexp"):
            return _named("ldexp", found.dtype)
    return ()


def _binary(op: Op, dtype: Dtype) -> str:
    return "integer" if dtype.is_int else _OPERATIONS.get(op, op.value)


def _reduce(op: Reduction, dtype: Dtype) -> tuple[tuple[str, Dtype], ...]:
    """The lane operations of a reduction, then the reduction itself when a float's order is the routine's: integer
    addition is exact in any order, so an integer reduction is only its lanes."""
    if not _number(dtype):
        return ()
    if dtype.is_int:
        return (("integer", dtype),)
    ordered = (f"reduce {op.value}",) if op in _ROUTINE_ORDER else ()
    return tuple((name, dtype) for name in (*_REDUCTIONS[op], *ordered))


def _conversion(dtype: Dtype) -> tuple[str, Dtype]:
    return ("convert", dtype) if dtype.is_float else ("integer", dtype)


def _named(name: str, dtype: Dtype) -> tuple[tuple[str, Dtype], ...]:
    return ((name, dtype),) if _number(dtype) else ()


def _number(dtype: Dtype) -> bool:
    return dtype.is_int or dtype.is_float


def _refusal(name: str, dtype: Dtype, target: Target) -> tuple[str, str] | None:
    """Why `target` does not repeat the operation bit for bit, as the feature it is refused as and the reason; None when
    it does. An opaque compute is quoted from `facts.opacity`; an operation the table omits has no shared algorithm."""
    if (opaque := opaque_for(target, name)) is not None:
        return name, f"{opaque.name} on {target.arch} is opaque: {opaque.documented}"
    if name.startswith("reduce "):
        order = "the routine's reduction order differs across targets, and the canonical order is not built"
        return f"{name} on {dtype}", f"{order} (#reduce-canonical)"
    if name in ZERO_SIGN_ATOMICS and dtype.is_float:
        return f"{name} on {dtype}", ZERO_SIGN
    if (entry := PORTABLE.get(name)) is None:
        return f"{name} on {dtype}", f"{name} has no shared algorithm across targets"
    if dtype not in entry.dtypes:
        return f"{name} on {dtype}", f"{name} is portable for {_names(entry.dtypes)} only"
    if not dtype.is_float:
        return None
    flushes = target.denormal_flushes
    if flushes is None:
        return f"{name} on float32 subnormals", f"the float32 subnormal behavior of {name} is unmeasured"
    if name in flushes:
        return f"{name} on float32 subnormals", f"{name} flushes {flushes[name].name} float32 subnormals"
    return None


def portable_refusal(name: str, dtype: Dtype, target: Target) -> str | None:
    """Why `target` cannot repeat the operation `name` on `dtype` bit for bit under portable reproducibility, as the
    reason text; None when it can."""
    found = _refusal(name, dtype, target)
    return None if found is None else found[1]


def _names(dtypes: Iterable[Dtype]) -> str:
    return ", ".join(sorted(str(dtype) for dtype in dtypes))
