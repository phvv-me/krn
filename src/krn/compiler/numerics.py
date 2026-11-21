"""Call-site numerical choices, explained independently of compiler-wide options."""

import ast
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path

from krn._internals.nvvm.dialect import dialect_for
from krn._internals.nvvm.math_functions import printed_form
from krn._internals.operation import approximation
from krn.facts.opacity import opaque_for
from krn.facts.portability import PORTABLE, Portable
from krn.facts.targets import Feature, Target
from krn.runtime.settings import current_settings

from .._internals.composites import COMPOSITE_FILES
from ..errors import PrecisionWarning, SettingError, Span, TargetError
from .contract import Invariance, Reproducibility
from .dtypes import F32, F64, F128, U1, Dtype
from .invariance import INVARIANT, NONE
from .ir import (
    LIBM_PREFIX,
    Accumulate,
    Atomic,
    Binary,
    Cast,
    Const,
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
from .performance import warn_once
from .validity import children, walk

# The strict float32 operations a target may flush, by the names of `facts.targets.denormal_flushes`.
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
_COMPARISONS = frozenset({Op.LT, Op.LE, Op.GT, Op.GE, Op.EQ, Op.NE})
FLOAT32_NORMAL_MIN = 2.0**-126  # a float32 below this magnitude is subnormal
SUM_SHIELD = 2.0**-100  # a literal this large has a half ulp above every subnormal, so none survives a sum with it
# The float32 operations a reduction runs on each lane, as every backend's lane tree spells them: adds, muls and
# comparisons for a maximum or minimum. A mean is a sum divided by its count, so its division is not a lane operation.
_REDUCTIONS = {
    Reduction.SUM: ("add",),
    Reduction.PROD: ("mul",),
    Reduction.MAX: ("compare",),
    Reduction.MIN: ("compare",),
}
_ROUTINE_ORDER = (Reduction.SUM, Reduction.PROD)  # the orders a portable request cannot yet pin
# A float result of these depends on the order it is summed in; maxima and integer sums do not.
ORDER_SENSITIVE_REDUCTIONS = frozenset({Reduction.SUM, Reduction.PROD})
_INTEGER_FUNCTIONS = frozenset({Fn.ABS, Fn.MAXIMUM, Fn.MINIMUM})  # the functions that are exact on integers
ZERO_SIGN_OPS = (
    "max",
    "min",
)  # the float atomics whose result for equal zeros of either sign NVIDIA leaves unspecified
ZERO_SIGN_ATOMICS = frozenset({"atomic max", "atomic min"})
ZERO_SIGN = (
    "the sign of zero is unspecified: NVIDIA's float atomic max and min may keep +0 or -0 for equal zeros, where the "
    "krn orders +0 above -0, so a device run can differ in that sign only"
)


def expressions(kernel: Kernel) -> Iterator[Expr]:
    def visit(expression: Expr) -> Iterator[Expr]:
        yield expression
        for child in children(expression):
            yield from visit(child)

    return (found for statement in walk(kernel.body) for child in children(statement) for found in visit(child))


def fast_calls(kernel: Kernel) -> tuple[Intrinsic, ...]:
    calls = (found for found in expressions(kernel) if isinstance(found, Intrinsic))
    return tuple(call for call in calls if call.name.startswith("fast."))


def strict_operations(kernel: Kernel) -> tuple[tuple[str, Span], ...]:
    """Each float32 operation the kernel names that a target may flush and that can meet a subnormal, with the span of
    its expression."""
    found: list[tuple[str, Span]] = []
    for expression in expressions(kernel):
        match expression:
            case Binary(op=op, lhs=lhs, rhs=rhs) if (
                lhs.dtype == F32 and op in _OPERATIONS and not _shielded(op, lhs, rhs) and not _exact(op, lhs, rhs)
            ):
                found.append((_OPERATIONS[op], expression.span))
            case Math(fn=fn) if expression.dtype == F32:
                found.append((fn.value, expression.span))  # a Math function is named as the flush table names it
            case Intrinsic(name=name) if expression.dtype == F32 and _libm_name(name) is not None:
                found.append((_libm_name(name) or name, expression.span))
            case Reduce(op=op, acc=acc) if acc == F32:
                found.extend((name, expression.span) for name in _REDUCTIONS[op])
    return tuple(found)


def _libm_name(name: str) -> str | None:
    """The flush-table name of a libm intrinsic (`libm.exp` is exp) or of `ldexp`, and None for any other intrinsic."""
    if name.startswith(LIBM_PREFIX):
        return name.removeprefix(LIBM_PREFIX)
    return "ldexp" if name == "ldexp" else None


def _exact(op: Op, lhs: Expr, rhs: Expr) -> bool:
    """Whether a flush cannot change `op`: a difference of an operand with itself is zero flushed or not, a test of an
    operand against itself is decided by NaN, which a flush never makes, and the finiteness test is that difference
    compared with zero."""
    if op in (Op.SUB, Op.NE) and lhs == rhs:
        return True
    return (
        op is Op.EQ
        and isinstance(rhs, Const)
        and rhs.value == 0
        and isinstance(lhs, Binary)
        and lhs.op is Op.SUB
        and lhs.lhs == lhs.rhs
    )


def _shielded(op: Op, lhs: Expr, rhs: Expr) -> bool:
    """Whether a literal operand keeps `op` from meeting a float32 subnormal, so a flush cannot change its result: a sum
    or difference with a literal whose half ulp is above every subnormal, and a comparison with a nonzero normal
    literal."""
    for operand in (lhs, rhs):
        if not isinstance(operand, Const) or not isinstance(operand.value, float | int):
            continue
        magnitude = abs(operand.value)
        if op in (Op.ADD, Op.SUB) and magnitude >= SUM_SHIELD:
            return True
        if op in _COMPARISONS and magnitude >= FLOAT32_NORMAL_MIN:
            return True
    return False


def describe(call: Intrinsic, target: Target) -> str:
    name = call.name.removeprefix("fast.")
    lowering = f"an approximate {name} on {target.arch}"
    if target.prints_fast_form:
        lowering += f" ({printed_form(call.name, dialect_for(target))})"
    stated = approximation(call.name, target)
    if stated is None:
        raise TargetError(
            f"fast.math.{name}",
            target.arch,
            f"no approximate form is printed for the {target.dialect} dialect",
            f"the strict krn.math.{name}, which computes it precisely",
        )
    return (
        f"precision is reduced: fast.math.{name} lowers to {lowering}: {stated.accuracy}; {stated.relaxation}; "
        f"strict alternative: math.{name}, which computes it precisely"
    )


def describe_atomic(atomic: Atomic, target: Target) -> str:
    """The zero-sign rule of a float atomic max or min on `target`, which NVIDIA leaves unspecified."""
    return f"float atomic {atomic.op} on {atomic.dtype} on {target.arch}: {ZERO_SIGN}"


def explain(kernel: Kernel, target: Target) -> tuple[str, ...]:
    calls = {call.name: call for call in reversed(fast_calls(kernel))}
    notes = [describe(call, target) for call in calls.values()]
    atomics = [describe_atomic(found, target) for found in _zero_sign_atomics(kernel, target)]
    return tuple(dict.fromkeys([*notes, *atomics]))


def _zero_sign_atomics(kernel: Kernel, target: Target) -> Iterator[Atomic]:
    """The float atomic max and min of the kernel on an NVIDIA target, whose sign of zero is unspecified."""
    for found in expressions(kernel):
        zero_open = target.atomic_zero_sign_open
        if isinstance(found, Atomic) and found.op in ZERO_SIGN_OPS and found.dtype.is_float and zero_open:
            yield found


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
    sites = [(found.dtype, found.span) for found in expressions(kernel)]
    sites += [(var.dtype, var.span) for var in (*kernel.locals, *kernel.tiles)]
    sites += [(slot.dtype, kernel.span) for name, kind in kernel.abi for slot in slots(name, kind)]
    sites += [(ref.type.dtype, kernel.span) for ref in kernel.shared]
    wide = [(dtype, span) for dtype, span in sites if F64 in (dtype, dtype.part)]
    if wide:
        raise float64_refusal(target, wide[0][1], wide[0][0])


def refuse_float128(kernel: Kernel, target: Target) -> None:
    """Refuse the first f128 parameter, local or value on a target that does not compute binary128: every one but
    the NVIDIA devices of compute capability 10.0 and later, where CUDA has its FP128 functions."""
    if target.has(Feature.FLOAT128):
        return
    sites = [(found.dtype, found.span) for found in expressions(kernel)]
    sites += [(var.dtype, var.span) for var in (*kernel.locals, *kernel.tiles)]
    sites += [(slot.dtype, kernel.span) for name, kind in kernel.abi for slot in slots(name, kind)]
    wide = [span for dtype, span in sites if F128 in (dtype, dtype.part)]
    if wide:
        raise float128_refusal(target, wide[0])


def float128_refusal(target: Target, span: Span | None) -> TargetError:
    """The refusal of an f128 value on a target that does not compute binary128."""
    reason = "binary128 is computed only by an NVIDIA device of compute capability 10.0 or later"
    return TargetError("f128", target.arch, reason, "use f64, or run on such a device", span=span)


CORE = Path(__file__).resolve().parents[1] / "math" / "core"


@cache
def _composite_lines(path: Path) -> tuple[tuple[int, int], ...]:
    """The line ranges of the private functions of a file of `krn.math.core`: the composite bodies and the kernels they
    call, whose primitives are a composite's intermediates. A composite's call warns for its own operand instead
    (`capture`)."""
    tree = ast.parse(path.read_text())
    return tuple(
        (node.lineno, node.end_lineno or node.lineno)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_")
    )


def composite_intermediate(span: Span) -> bool:
    """Whether an operation sits in a composite's body, so its flush is covered by the composite's documented bound."""
    path = Path(span.file).resolve()
    if path.parent != CORE or path.stem not in COMPOSITE_FILES:
        return False
    return any(start <= span.line <= end for start, end in _composite_lines(path))


def check(kernel: Kernel, target: Target) -> None:
    for call in fast_calls(kernel):
        warn_once(kernel.name, target.arch, call.name, describe(call, target), PrecisionWarning, call.span, kernel.span)
    check_invariance(kernel, target)
    settings = current_settings()
    if settings.numerics.reproducibility is Reproducibility.PORTABLE:
        check_portable(kernel, settings.numerics.portable)
        return
    for operation, span in strict_operations(kernel):
        if composite_intermediate(span):
            continue
        if target.denormal_flushes and operation in target.denormal_flushes and settings.warn.warn_denormal_flush:
            warn_once(
                kernel.name,
                target.arch,
                f"denormal-flush:{operation}",
                denormal_message(operation, target),
                PrecisionWarning,
                span,
                kernel.span,
            )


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
    Index intrinsics and other exact reads are not operations; `fast.*` calls and atomics claim none."""
    for statement in walk(kernel.body):
        if isinstance(statement, Accumulate):
            yield "matrix accumulate", NONE, statement.span
    for found in expressions(kernel):
        match found:
            case Binary(op=op) | Unary(op=op) | Reduce(op=op):
                yield op.name.lower(), INVARIANT.get(op, NONE), found.span
            case Math(fn=fn):
                yield fn.name.lower(), INVARIANT.get(fn, NONE), found.span
            case Intrinsic(name=name) if name.startswith("fast."):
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
                return ()  # a boolean operation computes nothing on the device: u1 is an integer kind, so test it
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
        case Intrinsic(name=name) if name.startswith("fast."):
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


def denormal_message(operation: str, target: Target) -> str:
    return (
        f"{operation} flushes float32 subnormal operands and results on {target.arch}, so a device run differs from "
        "an exact run for subnormal inputs; keep values normal, "
        "or disable warn.warn_denormal_flush"
    )
