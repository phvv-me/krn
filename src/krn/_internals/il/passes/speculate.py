"""A guarded read as a read that always runs.

`x[i] if i < n else 0` reads at `i`, or at element 0 where the guard fails, and then selects the value. Where a branch
holds its loads back (`Target.branch_holds_loads`), the reads around it then leave together: the merge of 64 key
ranges took 3.3 us on an M5 Ultra this way and 11.9 with a branch around each read (2026-12-23). A guard that itself
waits for a read stays a branch, since its read would leave no earlier."""

from collections.abc import Iterator
from dataclasses import replace
from functools import cached_property

from ....compiler.dtypes import Dtype
from ....compiler.ir import Op as Arith
from ..builder import Rewriter
from ..context import Context, Pass
from ..ops import Atomic, Binary, Cast, Const, For, If, Load, Op, Select, Unary, While, Yield
from ..regions import Decision, Kernel, Region, walk
from ..types import element
from ..values import Value

MOST = 16
"""The most operations of a branch that a lane may run for nothing where the guard fails."""


class SpeculatePass(Pass):
    """Rewrites each branch that only reads elements of launch tensors and computes on them."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        arms = (arm for op in walk(kernel.body) if isinstance(op, If) and op.results for arm in op.regions())
        if not context.target.branch_holds_loads or not any(
            isinstance(each, Load) for arm in arms for each in walk(arm)
        ):
            return kernel
        filled = {each.name for each in context.facts if each.filled}
        rewrite = _Speculate({param for param in kernel.params if param.name in filled})
        made = rewrite.run(kernel)
        if not rewrite.reads:
            return kernel
        why = "a branch holds its loads back here, so each reads element 0 where its guard fails and a select drops it"
        decision = Decision("speculate", "guarded reads that always run", why, value=str(rewrite.reads))
        return replace(made, decisions=(*made.decisions, decision))


class _Speculate(Rewriter):
    """The rewrite. `tensors` are the launch tensors that hold an element, so element 0 of each may always be read, and
    `waiting` the values that wait for a read."""

    def __init__(self, tensors: set[Value]) -> None:
        self.tensors = tensors
        self.reads = 0

    @cached_property
    def waiting(self) -> set[Value]:
        return _waiting(self.kernel)

    def visit_If(self, op: If) -> None:
        then, orelse, guard = self.rewrite_region(op.then), self.rewrite_region(op.orelse), self.lookup(op.cond)
        inner = (*then.ops, *orelse.ops)
        reads = sum(isinstance(each, Load) for each in inner)
        taken = op.results and reads and len(inner) <= MOST and all(map(self._runs_anywhere, inner))
        if not taken or op.cond in self.waiting:
            self.builder.emit(replace(op, cond=guard, then=then, orelse=orelse))
            return
        self.reads += reads
        with self.builder.at(op.span):
            held, other = self._inlined(then, guard, holds=True), self._inlined(orelse, guard, holds=False)
            for result, value, rest in zip(op.results, held, other, strict=True):
                self.builder.emit(Select(guard, value, rest, results=(result,)))

    def _runs_anywhere(self, op: Op) -> bool:
        """Whether `op` may run where its guard fails: a read of one element, or plain arithmetic that cannot trap."""
        match op:
            case Load():
                return op.ptr in self.tensors and isinstance(op.results[0].type, Dtype)
            case Binary(op=Arith.DIV | Arith.MOD):
                return element(op.results[0].type).is_float
        return isinstance(op, Binary | Cast | Const | Select | Unary | Yield)

    def _inlined(self, region: Region, guard: Value, *, holds: bool) -> tuple[Value, ...]:
        """The operations of `region`, which runs where `guard` is `holds`, in the open. Returns what it yields."""
        *body, end = region.ops
        for each in body:
            if isinstance(each, Load):
                first = self.builder.const(0, each.index.type)
                arms = (each.index, first) if holds else (first, each.index)
                each = replace(each, index=self.builder.select(guard, *arms))
            self.builder.emit(each)
        return end.operands()


def _waiting(kernel: Kernel) -> set[Value]:
    """The values that wait for a read, through arithmetic, through branches and through what loops carry."""
    found: set[Value] = set()
    before = -1
    while before < len(found):
        before = len(found)
        for op in walk(kernel.body):
            if isinstance(op, Load | Atomic) or not found.isdisjoint(op.operands()):
                found.update(op.results)
            if op.regions():
                found.update(*(linked for linked in _flows(op) if not found.isdisjoint(linked)))
    return found


def _flows(op: Op) -> Iterator[tuple[Value, ...]]:
    """The values of a loop or a branch that hold one carried value or one result, position by position."""
    ends = [region.ops[-1].operands() for region in op.regions() if region.ops]
    match op:
        case For():
            yield from zip(op.inits, op.body.args[1:], *ends, op.results, strict=False)
        case While():
            carried = op.cond.ops[-1].operands()[1:]
            yield from zip(op.inits, op.cond.args, carried, op.body.args, ends[-1], op.results, strict=False)
        case If():
            yield from zip(op.results, *ends, strict=False)


__all__ = ["SpeculatePass"]
