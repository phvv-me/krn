from collections.abc import Callable
from dataclasses import replace

from ....compiler.contract import Reproducibility
from ....facts.targets import Target
from ...dataclass import node
from .. import ops
from ..builder import Rewriter
from ..context import Context, Pass, Refusal
from ..ops import Const, Op
from ..regions import Decision, Dispatches, Kernel, walk
from ..values import ConstValue, Value
from .dispatch import split
from .table import TABLE, Direct, Site, Table

MAX_ROUNDS = 8


def constants(kernel: Kernel) -> dict[Value, ConstValue]:
    """The value of every constant of the kernel, so a row can tell an operand all lanes share from one that differs."""
    return {result: op.value for op in walk(kernel.body) if isinstance(op, Const) for result in op.results}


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
        if not self.table.answers(op):
            self.copy(op)
            return
        here = replace(self.site, source=op)
        found = self.table.resolve(op, here)
        if found is None or found.action is Direct.KEEP:
            self.copy(op)
            return
        with self.builder.at(op.span), self.builder.noted(("row", found.name)):
            replacements = found.action(self.builder, op.map_operands(self.lookup), here)
        if replacements is None:
            self.copy(op)
            return
        if not replacements and isinstance(op, ops.Intrinsic):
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
        index, *carried = op.body.args
        body = self.rewrite_region(op.body, (index, *self.renewed(carried, renamed.inits)))
        self.builder.emit(replace(renamed, body=body, results=self.renewed(op.results, renamed.inits)))

    def visit_While(self, op: ops.While) -> None:
        """The same for a `while`: both of its regions take the carried values as arguments."""
        renamed = op.map_operands(self.lookup)
        assert isinstance(renamed, ops.While)
        cond, body = (self.rewrite_region(each, self.renewed(each.args, renamed.inits)) for each in op.regions())
        self.builder.emit(replace(renamed, cond=cond, body=body, results=self.renewed(op.results, renamed.inits)))

    def visit_If(self, op: ops.If) -> None:
        """A branch whose yielded values a row retypes (the fragments of a product loaded two ways) has results of the
        types its regions now yield: both regions are rewritten first, and each result takes the type of its yield."""
        renamed = op.map_operands(self.lookup)
        assert isinstance(renamed, ops.If)
        then, orelse = self.rewrite_region(op.then), self.rewrite_region(op.orelse)
        results = self.renewed(op.results, ops.yielded(then) or ops.yielded(orelse))
        self.builder.emit(replace(renamed, then=then, orelse=orelse, results=results))


@node
class Legalize(Pass):
    """Planned in, legal out: a `Kernel`, or the `Dispatches` of a kernel with device barriers."""

    table: Table = TABLE

    def run(self, kernel: Kernel, context: Context) -> Kernel | Dispatches:
        launches = split(kernel)
        legal = tuple(self._launch(each, context) for each in launches)
        return legal[0] if len(legal) == 1 else Dispatches(kernel.name, legal)

    def _launch(self, kernel: Kernel, context: Context) -> Kernel:
        """One launch after the rounds of rows that rewrite it, to the last that changes nothing."""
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
        if any(name.startswith("pinned.") for name in applied):
            known = {choice.value for choice in kernel.decisions}
            for op in walk(kernel.body):
                instruction = str(dict(op.fields).get("instruction", "")) if isinstance(op, ops.VendorOp) else ""
                if instruction and instruction not in known:
                    known.add(instruction)
                    decisions += (Decision("legalize", op.head, "selected instruction", op.span, value=instruction),)
        return replace(kernel, decisions=(*kernel.decisions, *decisions))


def legalize(kernel: Kernel, context: Context) -> Kernel | Dispatches:
    """`kernel` at the legal stage for `context.target`: one kernel, or the launches of one with device barriers."""
    return Legalize().run(kernel, context)


def spells_directly(target: Target) -> Callable[[Op], bool]:
    """Whether `target` spells a planned node in one instruction, with a row of its own.

    The collectives pass asks it before it expands the node."""
    site = Site(target=target, reproducibility=Reproducibility.NATIVE, threads=target.warp_size, consts={})

    def spells(op: Op) -> bool:
        try:
            found = TABLE.resolve(op, replace(site, source=op))
        except Refusal:
            return False
        return found is not None and any(cls is not Target for cls in found.rule.targets)

    return spells
