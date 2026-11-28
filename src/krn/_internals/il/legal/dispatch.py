"""A kernel with grid barriers is several launches: a `Barrier(DEVICE)` at the top level of the body ends one launch and
starts the next, and nothing a launch computes lives on but what it wrote to a workspace.

The chunk plan of `passes/chunks.py` builds the kernel so: every device barrier is a direct operation of the body,
no value crosses one (a phase rebuilds the constants and indices it needs), and the values that must cross go through
a workspace buffer, the same pointer in every phase. So a phase is its operations cut at the barriers, plus the launch
extents and workspace counts the launch is made of, which are defined in the body's first operations. A phase that
reads a value of another phase is refused by name.

Shared and local memory last one launch, so a launch that reads a top-level `alloc_shared` or `alloc_local` declares it
again (the same value, empty); what a phase leaves in one does not reach the next, and the plan passes it through a
workspace.
"""

from dataclasses import replace

from .. import ops
from ..context import Refusal
from ..ops import BarrierScope, Op
from ..regions import Kernel, Region
from ..values import Value

# the operations a launch may recompute: every launch of the plan has the same grid and block, so a coordinate
# (`thread.rank`, `block.id`) a pass hoisted above the first barrier means the same in each
PURE = (ops.Const, ops.Binary, ops.Unary, ops.Cast, ops.Select, ops.Math, ops.Index)
DECLARED = (ops.AllocShared, ops.AllocLocal)  # memory of one launch: each launch that reads one declares it again


def _walk(found: tuple[Op, ...]) -> list[Op]:
    """Every operation of `found` and of the regions inside them."""
    walked: list[Op] = []
    for op in found:
        walked.append(op)
        for region in op.regions():
            walked.extend(_walk(region.ops))
    return walked


def _free(phase: tuple[Op, ...], extra: tuple[Value, ...]) -> list[Value]:
    """The values `phase` reads (and `extra`, the launch and workspace counts) that it does not define, in order."""
    walked = _walk(phase)
    defined = {result for op in walked for result in op.results}
    defined.update(arg for op in walked for region in op.regions() for arg in region.args)
    seen: dict[Value, None] = {}
    for value in (*(operand for op in walked for operand in op.operands()), *extra):
        if value not in defined:
            seen.setdefault(value)
    return list(seen)


def split(kernel: Kernel) -> tuple[Kernel, ...]:
    """The launches of `kernel`: one kernel when it has no device barrier, else one a phase."""
    phases: list[list[Op]] = [[]]
    for op in kernel.body.ops:
        if isinstance(op, ops.Barrier) and op.scope is BarrierScope.DEVICE:
            phases.append([])
        else:
            phases[-1].append(op)
    if len(phases) == 1:
        return (kernel,)
    order = {id(op): position for position, op in enumerate(kernel.body.ops)}
    definitions = {result: op for op in kernel.body.ops for result in op.results}
    inputs = {*kernel.params, *(w.ptr for w in kernel.workspaces)}
    needed = (*kernel.launch.grid, *kernel.launch.block, *(w.count for w in kernel.workspaces))
    return tuple(
        _launch(kernel, index, tuple(phase), definitions, inputs, needed, order) for index, phase in enumerate(phases)
    )


def _launch(
    kernel: Kernel,
    index: int,
    phase: tuple[Op, ...],
    definitions: dict[Value, Op],
    inputs: set[Value],
    needed: tuple[Value, ...],
    order: dict[int, int],
) -> Kernel:
    """The launch of one phase: its operations after the recomputable operations it reads from outside it."""
    mine = {id(op) for op in phase}
    copied: dict[int, Op] = {}
    pending = _free(phase, needed)
    while pending:
        value = pending.pop()
        source = definitions.get(value)
        if value in inputs or source is None or id(source) in mine or id(source) in copied:
            continue
        if not isinstance(source, (*PURE, *DECLARED)):
            raise Refusal(
                kernel.name,
                f"phase {index} reads {value}, defined by `{source.head}` of an earlier phase: a value that crosses a "
                "device barrier goes through a workspace",
                source.span,
            )
        copied[id(source)] = source
        pending.extend(source.operands())
    body = (*sorted(copied.values(), key=lambda op: order[id(op)]), *phase)
    return replace(kernel, name=f"{kernel.name}_phase{index}", body=Region((), body))
