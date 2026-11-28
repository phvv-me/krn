"""The pass from the planned stage to the legal one: each node with a row becomes what the row says, until every node is
one the target spells.

A row may emit planned nodes of its own (the butterfly of a group reduction is planned shuffles), so the pass runs again
until a round rewrites nothing. A fragment a row retypes (an accumulator carried by a loop) retypes its loop's
arguments and results with it. A loop distributed over a level's units (blocks, threads, lanes) becomes the serial loop
that one unit runs, since the dialects have no distributed loop. A kernel with device barriers is split into one launch
a phase (`dispatch.split`), each legalized alone. The result is checked by the legal verifier, which names any node that
does not belong.
"""

from collections.abc import Callable
from dataclasses import replace

from ....compiler.contract import Reproducibility
from ....facts.targets import Target
from .. import ops, verify
from ..builder import Rewriter
from ..context import Context, Pass, Refusal
from ..ops import Const, IndexKind, Op
from ..regions import Decision, Dispatches, Kernel, Region, kernel_ops
from ..types import Level, Stage
from ..values import ConstValue, Value
from .dispatch import split
from .shared import convert
from .table import TABLE, Direct, Refused, Site, Table, refusal

MAX_ROUNDS = 8  # the deepest chain of rows that emit planned nodes: reduce, then shuffle, with room to spare
DIRECT = (ops.FragZero,)  # the planned classes the legal stage keeps: a zero fragment, spelled by its type


def constants(kernel: Kernel) -> dict[Value, ConstValue]:
    """The value of every constant of the kernel, so a row can tell an operand all lanes share from one that differs."""
    return {result: op.value for op in kernel_ops(kernel) if isinstance(op, Const) for result in op.results}


class Legalizer(Rewriter):
    """One round of the pass: resolves each node on the site's target and applies its row."""

    def __init__(self, table: Table, site: Site) -> None:
        self.table = table
        self.site = site
        self.rewritten = 0
        self.applied: dict[str, int] = {}
        self.notes: dict[str, str] = {}

    def visit(self, op: Op) -> None:
        if (handler := getattr(self, f"visit_{type(op).__name__}", None)) is not None:
            handler(op)
            return
        here = replace(self.site, source=op)
        found = self.table.resolve(op, here)
        if found is None or found.action is Direct.KEEP:
            self.copy(op)
            return
        if isinstance(found.action, Refused):
            raise refusal(found.action, self.site.target, op.span)
        with self.builder.at(op.span), self.builder.noted(("row", found.name)):
            replacements = found.action(self.builder, op.map_operands(self.lookup), here)
        if replacements is None:
            self.copy(op)
            return
        if not replacements and isinstance(op, ops.Intrinsic):
            # a vendor call that is an effect, as `warp.sync` is, has a dummy result nothing reads: a zero stands in
            replacements = tuple(self.builder.const(0, old.type) for old in op.results)
        for old, new in zip(op.results, replacements, strict=True):
            self.bind(old, new)
        self.applied_row(found.name, found.note)

    def applied_row(self, name: str, note: str) -> None:
        """Count one use of the row `name`, which a round that rewrote anything is not the last."""
        self.rewritten += 1
        self.applied[name] = self.applied.get(name, 0) + 1
        self.notes[name] = note

    def visit_For(self, op: ops.For) -> None:
        """A loop whose carried values a row retypes carries the new types: the body's arguments and the loop's results
        are new values of the type of their initial values."""
        renamed = op.map_operands(self.lookup)
        assert isinstance(renamed, ops.For)
        if renamed.level.distributed:
            self._spread(op, renamed)
            return
        index, *carried = op.body.args
        arguments = tuple(self.fresh(old, init.type) for old, init in zip(carried, renamed.inits, strict=True))
        for old, new in zip(carried, arguments, strict=True):
            self.bind(old, new)
        body = self.rewrite_region(op.body, (index, *arguments))
        results = tuple(self.fresh(old, init.type) for old, init in zip(op.results, renamed.inits, strict=True))
        for old, new in zip(op.results, results, strict=True):
            self.bind(old, new)
        self.builder.emit(replace(renamed, body=body, results=results))

    def _spread(self, op: ops.For, renamed: ops.For) -> None:
        """A loop distributed over the units of its level (the blocks of the grid, the threads of a block, the lanes
        of a group) is the loop one unit runs: iteration `k` belongs to unit `k % units`, so the unit starts
        `unit * step` past `start` and strides by `units * step`. A distributed loop carries no value."""
        b = self.builder
        with b.at(op.span), b.noted(("row", f"distributed.{renamed.level}")):
            unit, units = self._unit(renamed.level)
            kind = renamed.start.type
            step = b.mul(convert(b, units, kind), renamed.step)
            start = b.add(renamed.start, b.mul(convert(b, unit, kind), renamed.step))
        body = self.rewrite_region(op.body)
        self.builder.emit(replace(renamed, level=Level.SERIAL, start=start, step=step, body=body))
        self.applied_row(f"distributed.{renamed.level}", "a loop over the units of its level is the loop one unit runs")

    def _unit(self, level: Level) -> tuple[Value, Value]:
        """The index of the calling unit among its level's units, and how many there are."""
        b = self.builder
        match level:
            case Level.BLOCK:
                rank = b.index(IndexKind.THREAD_RANK)
                return rank, b.const(self.site.threads, rank.type)
            case Level.GROUP:
                lane = b.index(IndexKind.LANE_ID)
                return lane, b.const(self.site.target.warp_size, lane.type)
            case _:
                x, y, z = (b.index(IndexKind.GRID_DIM, axis) for axis in ops.Axis)
                return b.index(IndexKind.BLOCK_RANK), b.mul(b.mul(x, y), z)

    def visit_While(self, op: ops.While) -> None:
        """The same for a `while`: both of its regions take the carried values as arguments."""
        renamed = op.map_operands(self.lookup)
        assert isinstance(renamed, ops.While)
        inits = renamed.inits

        def carry(region_args: tuple[Value, ...]) -> tuple[Value, ...]:
            arguments = tuple(self.fresh(old, init.type) for old, init in zip(region_args, inits, strict=True))
            for old, new in zip(region_args, arguments, strict=True):
                self.bind(old, new)
            return arguments

        cond = self.rewrite_region(op.cond, carry(op.cond.args))
        body = self.rewrite_region(op.body, carry(op.body.args))
        results = tuple(self.fresh(old, init.type) for old, init in zip(op.results, inits, strict=True))
        for old, new in zip(op.results, results, strict=True):
            self.bind(old, new)
        self.builder.emit(replace(renamed, cond=cond, body=body, results=results))

    def visit_If(self, op: ops.If) -> None:
        """A branch whose yielded values a row retypes (the fragments of a product loaded two ways) has results of the
        types its regions now yield: both regions are rewritten first, and each result takes the type of its yield."""
        renamed = op.map_operands(self.lookup)
        assert isinstance(renamed, ops.If)
        then, orelse = self.rewrite_region(op.then), self.rewrite_region(op.orelse)
        yielded = _yielded(then) or _yielded(orelse)
        results = tuple(self.fresh(old, value.type) for old, value in zip(op.results, yielded, strict=True))
        for old, new in zip(op.results, results, strict=True):
            self.bind(old, new)
        self.builder.emit(replace(renamed, then=then, orelse=orelse, results=results))


def _yielded(region: Region) -> tuple[Value, ...]:
    """The values a region hands on: those of its closing `Yield`, none for a region that does not end in one."""
    last = region.ops[-1] if region.ops else None
    return last.values if isinstance(last, ops.Yield) else ()


class Legalize(Pass):
    """Planned in, legal out: a `Kernel`, or the `Dispatches` of a kernel with device barriers."""

    def __init__(self, table: Table = TABLE) -> None:
        self.table = table

    def run(self, kernel: Kernel, context: Context) -> Kernel | Dispatches:
        launches = split(kernel)
        legal = tuple(self._launch(each, context, split_kernel=len(launches) > 1) for each in launches)
        if len(legal) == 1:
            return legal[0]
        plan = Dispatches(kernel.name, legal)
        verify.dispatches(plan, direct=DIRECT, target=context.target)
        return plan

    def _launch(self, kernel: Kernel, context: Context, *, split_kernel: bool) -> Kernel:
        """One launch at the legal stage: the rounds of rows to a fixpoint, then the legal verifier (a phase of a split
        kernel is checked with the plan, which also checks its workspaces)."""
        reproducibility = kernel.contract.reproducibility if kernel.contract else Reproducibility.NATIVE
        applied: dict[str, int] = {}
        notes: dict[str, str] = {}
        for _ in range(MAX_ROUNDS):
            site = Site(
                target=context.target,
                reproducibility=reproducibility,
                threads=context.threads,
                consts=constants(kernel),
            )
            round_ = Legalizer(self.table, site)
            kernel = round_.run(kernel)
            for name, count in round_.applied.items():
                applied[name] = applied.get(name, 0) + count
            notes |= round_.notes
            if not round_.rewritten:
                break
        else:
            raise Refusal(kernel.name, f"legalization did not settle in {MAX_ROUNDS} rounds: {sorted(applied)}")
        decisions = tuple(Decision("legalize", f"{name} x{count}", notes[name]) for name, count in applied.items())
        legal = replace(kernel, stage=Stage.LEGAL, decisions=(*kernel.decisions, *decisions))
        if not split_kernel:
            verify.legal(legal, direct=DIRECT, target=context.target)
        return legal


def legalize(kernel: Kernel, context: Context) -> Kernel | Dispatches:
    """`kernel` at the legal stage for `context.target`: one kernel, or the launches of one with device barriers."""
    return Legalize().run(kernel, context)


def spells_directly(target: Target, table: Table = TABLE) -> Callable[[Op], bool]:
    """The question the collectives pass asks of a planned node before it expands it: does `target` spell it in one
    instruction, with a row of its own? A row every target has (the shuffle butterfly) is not one, and a node whose
    class has no row on the target is not either, so the pass expands it as before. The mode is the default one."""
    site = Site(target=target, reproducibility=Reproducibility.NATIVE, threads=target.warp_size, consts={})

    def spells(op: Op) -> bool:
        try:
            found = table.resolve(op, replace(site, source=op))
        except Refusal:
            return False
        return found is not None and any(cls is not Target for cls in found.rule.targets)

    return spells
