"""Admission: the features, instructions and shared memory a kernel needs, checked against its target, so no backend
compiles a construct its target lacks.

A refusal names the feature, the target, the reason and what to do instead, and `Refusal.error()` raises it as a
`TargetError`.
"""

from collections.abc import Iterable, Iterator

from .._internals import operation
from .._internals.dataclass import value
from ..errors import Span, TargetError
from ..facts import catalog
from ..facts.targets import Feature, Target
from .ir import Intrinsic, Kernel, TensorRef, is_elementwise
from .space import expressions, nested
from .validity import walk

STATIC_SHARED_BYTES = 48 * 1024


@value
class Refusal:
    """Why a target cannot take a request: the feature in question, the target, the reason and what to do instead."""

    feature: str
    target: str
    reason: str
    instead: str
    span: Span | None = None

    def error(self) -> TargetError:
        return TargetError(self.feature, self.target, self.reason, self.instead, span=self.span)


def target_refusal(kernel: Kernel, target: Target) -> Refusal | None:
    """The first feature, instruction or shared-memory bound the kernel needs and the target lacks, explained; None when
    the target has them all. Every backend admits through it, so none compiles a construct its target lacks."""
    for feature, why in _needs(kernel):
        if not target.has(feature):
            name = feature.value.replace("_", " ")
            instead = f"use a target with {name}, or remove the construct that needs it"
            return Refusal(feature=name, target=target.arch, reason=why, instead=instead, span=kernel.span)
    mode = kernel.contract.reproducibility  # the mode the kernel was captured under selects its rows
    for call in _instructions(kernel):
        if operation.declares(call.name):  # the operation that prints the name resolves it, and names its own refusal
            operands = tuple(arg.dtype for arg in call.args)
            if (refused := operation.printed_refusal(call.name, target, operands, mode)) is not None:
                reason, instead = refused.reason, refused.instead
                feature = f"the operation {call.name}"
                return Refusal(feature=feature, target=target.arch, reason=reason, instead=instead, span=call.span)
            if operation.states_target(call.name, target, operands, mode):  # the printed row names this target
                continue
        if (entry := catalog.BY_NAME.get(call.name)) is None:  # a packed lane of a general function: its table gates it
            continue
        if not entry.available_on(target):
            return Refusal(
                feature=f"the instruction {entry.name}",
                target=target.arch,
                reason=_unavailable(entry, target),
                instead=f"use a target that has `{entry.name}`, or remove the call",
                span=call.span,
            )
    return shared_refusal(kernel, target)


def shared_refusal(kernel: Kernel, target: Target) -> Refusal | None:
    """The block-shared arrays of the kernel refused when they exceed the target's shared memory, None when they fit.
    Every backend admits through it, so a tile a device cannot hold fails on every backend."""
    if (shared := shared_array_bytes(kernel.shared)) > (limit := target.shared_bytes):
        return Refusal(
            feature="shared memory",
            target=target.arch,
            reason=f"the block-shared arrays need {shared} bytes, and {target.arch} admits {limit} bytes",
            instead="use stages=AUTO, which picks the most stages that fit, or smaller tiles",
            span=next((ref.span for ref in kernel.shared if ref.span is not None), kernel.span),
        )
    return None


def _needs(kernel: Kernel) -> Iterator[tuple[Feature, str]]:
    """The target features a kernel cannot run without, each with the construct that needs it."""
    if kernel.shared:
        yield Feature.SHARED_MEMORY, "the kernel declares block-shared arrays"
    if kernel.cooperative:
        yield Feature.GRID_SYNC, "the kernel calls grid.sync(), which needs a cooperative launch"


def _instructions(kernel: Kernel) -> Iterator[Intrinsic]:
    """Every catalog instruction the kernel calls, the ones nested in other expressions included, and those in the
    bodies and results of the functions its `Call`s name. A libm call is a printed name the printer spells for the
    dialect, not a catalog row, so it is not one."""
    results = (function.result for function in kernel.functions if function.result is not None)
    statements = (statement for body in (kernel.body, *(f.body for f in kernel.functions)) for statement in walk(body))
    for expression in (*(e for statement in statements for e in expressions(statement)), *results):
        yield from (found for found in nested(expression) if isinstance(found, Intrinsic) and not is_elementwise(found))


def _unavailable(entry: catalog.Entry, target: Target) -> str:
    """Why the target lacks the instruction: the feature it needs, or that it has no spelling for it."""
    if entry.feature is not None and not target.has(entry.feature):
        return f"needs {entry.feature.name}, which target {target.arch} lacks"
    return f"has no lowering for target {target.arch}: {entry.note or 'no instruction'}"


def shared_array_bytes(refs: Iterable[TensorRef]) -> int:
    """The bytes of the block-shared arrays, unaligned."""
    return sum(ref.extent * ref.type.dtype.storage_bytes for ref in refs)
