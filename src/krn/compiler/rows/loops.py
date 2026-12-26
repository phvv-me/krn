"""A loop over the elements of a row as the operations on the whole row that give the same.

A plain loop is one thread's work: the sum of a row of 1,000,000 values took an RTX 5080 22,468 us as a loop, and 19 as
the fold that all threads of the row share (2026-12-25)."""

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator
from contextlib import suppress
from dataclasses import replace
from itertools import product
from typing import TYPE_CHECKING

from ...errors import CaptureError
from ...runtime.settings import current_settings
from ..contract import NumericContract, Reproducibility
from ..ir import (
    Assign,
    Atomic,
    Binary,
    Const,
    Expr,
    For,
    If,
    Load,
    Op,
    Reduce,
    SliceExpr,
    Stmt,
    Store,
    TensorRef,
    TileAssign,
    TileLoad,
    TileStore,
    TileType,
    Var,
    While,
    evaluated,
    mapped,
)
from ..validity import bodies, children, walk
from .exceptions import Kept
from .outcome import Outcome
from .terms import Facts, Place, element, nodes, reads, rewrite, swaps
from .whole import Whole

if TYPE_CHECKING:
    from ..builder.loops import Loops


class RowLoops:
    """Takes the loops of one pass of an `items` loop whole where they fold or scan a row.

    compared: whether the kernel compares its sums, whose loops then keep their order at a length that it knows.
    held: what a local or an element is known to hold at this point.
    nested: whether another loop runs this one again.
    ordered: whether a sum keeps the order of its loop, since the settings fix its bits or the kernel compares them.
    outside: the locals that the kernel had before the `items` loop.
    readers: the places whose own index or known value reads a local or a tensor.
    reads: how often the pass reads each local.
    shared: whether all threads of a block run the pass, so that a loop which only stores a row is taken whole too."""

    @staticmethod
    def _compares_totals(body: tuple[Stmt, ...]) -> bool:
        """Whether `body` asks whether a float that it adds up in a loop equals another.

        The same sum may round otherwise in another order, so that a loop finds its value again only in its own."""
        steps = [(each.var, reads(each.value)) for each in walk(body) if isinstance(each, Assign)]
        looped = {each for loop in walk(body) if isinstance(loop, For | While) for each in _changed(loop.body)}
        totals = {var for var, read in steps if var in looped and var in read and var.dtype.is_float}
        while more := {var for var, read in steps if totals & read} - totals:
            totals |= more
        return any(
            each.lhs.dtype.is_float and each.lhs != each.rhs and totals & reads(each)
            for each in nodes(*_roots(body))
            if isinstance(each, Binary) and each.op in (Op.EQ, Op.NE)
            if not isinstance(each.lhs, Const) and not isinstance(each.rhs, Const)
        )

    def __init__(self, owner: Loops, body: tuple[Stmt, ...], outside: Collection[str]) -> None:
        self.owner, self.outside, self.nested, self.shared = owner, outside, False, owner.tiled
        self.facts, self.held = Facts(), dict[Expr, Expr]()
        self.readers: defaultdict[Place | TensorRef, set[Expr]] = defaultdict(set)
        self.reads = _reads(body)
        contract = NumericContract(reproducibility=current_settings().numerics.reproducibility)
        fixed = contract.reproducibility is not Reproducibility.NATIVE
        self.compared = self._compares_totals(body)
        self.ordered = fixed or self.compared

    def _emit(self, statement: Stmt) -> dict[Expr, Expr]:
        """Emit what stands for `statement`, and give what its places then hold."""
        match statement:
            case For() | While():
                return self._whole(statement)
            case If(cond=cond, then=then, orelse=orelse):
                arms = [self.taken(arm) for arm in (then, orelse)]
                statement = If(cond, *map(self._folded_before, arms), span=statement.span)
        self.owner.out.append(statement)
        match statement:
            case Assign(var=var, value=value) if var not in reads(value):
                return {var: value}
            case Store(value=value):
                return {element(statement): value}
        return {}

    def _folded_before(self, arm: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        """`arm` with the folds of rows that it neither changes nor computes taken before its branch.

        All threads of a row share a fold there, where in a branch each thread would run the whole of it."""
        changed = _changed(arm)

        def before(value: Expr) -> Expr | None:
            if not isinstance(value, Reduce) or value.shape:
                return None
            return self.hold(value) if changed.isdisjoint(self.facts.read(value)) else None

        taken = rewrite(before)
        return tuple(mapped(each, taken) if isinstance(each, Assign | Store) else each for each in arm)

    def _forget(self, statement: Stmt) -> None:
        """Drop what `statement` may change."""
        known = Assign | For | If | Store | TileAssign | TileStore | While
        if not all(isinstance(each, known) for each in walk((statement,))):
            self.held = {}
        changed = _changed((statement,))
        for place in {place for each in changed for place in self.readers[each]}:
            if place in self.held and not changed.isdisjoint(self.facts.read(place, self.held[place])):
                del self.held[place]

    def _take(self, statement: Stmt) -> None:
        """Emit `statement`, or the arm that it takes where that is known, and keep track of what is known."""
        if isinstance(statement, If) and isinstance(decided := self.known(statement.cond), Const):
            for each in statement.then if decided.value else statement.orelse:
                self._take(each)
            return
        known = {place: self.known(value) for place, value in self._emit(statement).items()}
        self._forget(statement)
        self.held |= {place: value for place, value in known.items() if not self.facts.is_deep(value)}
        for place, value in known.items():
            for each in self.facts.read(place, value):
                self.readers[each].add(place)

    def _ways(self, loop: For | While) -> Iterator[For | While]:
        """The loop as it is, then with its inner loops taken whole: a fold of folds is one of a matrix."""
        yield loop
        match loop:
            case (
                For(hi=stop)
                | While(cond=Binary(op=Op.LT, rhs=stop) | Binary(op=Op.LAND, rhs=Binary(op=Op.LT, rhs=stop)))
            ) if any(isinstance(each, For | While) for each in loop.body):
                with suppress(CaptureError):
                    if self.count(stop) is None:
                        return
            case _:
                return
        before, nested, self.held, self.nested = self.held, self.nested, dict(self.held), True
        self._forget(loop)
        body = self.taken(loop.body)
        self.held, self.nested = before, nested
        if not any(isinstance(each, For | While) for each in walk(body)):
            yield replace(loop, body=body)

    def _whole(self, loop: For | While) -> dict[Expr, Expr]:
        """Emit what stands for `loop`, itself where nothing does, and give the constants that it leaves."""
        mark = len(self.owner.out)
        for way, turned in product(self._ways(loop), (False, True)):
            try:
                return Whole(self, Outcome(self, way, loop, turned=turned)).emit()
            except Kept:
                del self.owner.out[mark:]
        self.owner.out.append(loop)
        return {}

    def count(self, value: Expr) -> int | None:
        """The number that `value` is at this launch, None where it follows from no length and no constant."""
        return self.owner.whole_count(self.known(value), value.span)

    def drop(self, load: Expr, values: Iterable[Expr]) -> None:
        """Take back the store of an element that the next statements store again, unless something reads it."""
        reading, again = [*values], self.known(load)
        for place, statement in reversed([*enumerate(self.owner.out)]):
            if isinstance(statement, Store) and self.known(element(statement)) == again:
                if statement.tensor not in _tensors(reading, Load):
                    del self.owner.out[place]
                return
            if not isinstance(statement, Assign | Store | TileAssign):
                return
            reading += children(statement)

    def forwarded(self, body: Iterable[Stmt]) -> tuple[Stmt, ...]:
        """`body` with a row that it stored read from what it stored, and each row stored once."""
        rows: dict[TileLoad, Var] = {}
        last: dict[TileLoad, int] = {}
        again: set[int] = set()
        with self.owner.collecting() as out:
            for statement in body:
                now = statement if any(bodies(statement)) else mapped(statement, swaps({**rows}))
                values = [each for each in _roots((now,)) if not isinstance(each, SliceExpr)]
                changed, loaded = _changed((statement,)) | _tensors(values, Atomic), _tensors(values, Load, TileLoad)
                rows = {at: held for at, held in rows.items() if changed.isdisjoint({at.tensor, *reads(at, held)})}
                before, stale = last, changed | loaded
                last = {at: place for at, place in last.items() if stale.isdisjoint({at.tensor, *reads(at)})}
                if not isinstance(now, TileStore):
                    out.append(now)
                    continue
                row = TileLoad(TileType(now.value.dtype, now.value.shape), now.tensor, now.slices, span=now.span)
                if row in before and now.tensor not in loaded:
                    again.add(before[row])
                rows[row] = now.value if isinstance(now.value, Var) else self.hold(now.value)
                last[row] = len(out)
                out.append(replace(now, value=rows[row]))
        return tuple(each for place, each in enumerate(out) if place not in again)

    @staticmethod
    def has_rows(body: tuple[Stmt, ...]) -> bool:
        """Whether `body` reads a whole row, which the threads of a block then share."""
        return bool(_tensors(_roots(body), TileLoad))

    def hold(self, value: Expr) -> Var:
        """A new local that holds `value`."""
        var = Var(value.type, self.owner.fresh("_row"), span=value.span)
        (self.owner.tiles if value.shape else self.owner.locals)[var.name] = var
        self.owner.out.append((TileAssign if value.shape else Assign)(var, value, span=value.span))
        return var

    def known(self, value: Expr) -> Expr:
        """`value` with each local written as what it is known to hold."""
        return rewrite(lambda each: self.held.get(each) if isinstance(each, Var) else None)(value)

    def outliving(self, names: Iterable[Place], loop: For | While) -> set[Place]:
        """Those locals of `names` that something reads after `loop`."""
        inside, names = _reads((loop,)), [each for each in names if isinstance(each, Var)]
        return {var for var in names if var.name in self.outside or self.reads[var] > inside[var]}

    def taken(self, body: Iterable[Stmt]) -> tuple[Stmt, ...]:
        """The statements of `body` with its loops taken whole. What they change is known among them alone."""
        before, self.held = self.held, dict(self.held)
        with self.owner.collecting() as out:
            for statement in body:
                self._take(statement)
        self.held = before
        return tuple(out)


def _changed(body: tuple[Stmt, ...]) -> set[Place | TensorRef]:
    """The locals and the tensors that the statements of `body` set or update."""
    names = (each.var for each in walk(body) if isinstance(each, Assign | TileAssign | For))
    stored = (each.tensor for each in walk(body) if isinstance(each, Store | TileStore))
    return {*names, *stored, *_tensors(_roots(body), Atomic)}


def _reads(body: tuple[Stmt, ...]) -> Counter[Place]:
    """How often `body` reads each local and each element."""
    found: Counter[Place] = Counter()
    for statement in walk(body):
        found.update(each for root in evaluated(statement) for each in reads(root))
    return found


def _roots(body: tuple[Stmt, ...]) -> list[Expr]:
    """The expressions that the statements of `body` hold themselves."""
    return [root for statement in walk(body) for root in children(statement)]


def _tensors(values: Iterable[Expr], *kinds: type[Atomic | Load | TileLoad]) -> set[TensorRef]:
    """The tensors that an expression of one of `kinds` in `values` takes."""
    return {each.tensor for each in nodes(*values) if isinstance(each, kinds)}
