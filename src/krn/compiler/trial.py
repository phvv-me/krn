from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain, combinations, count, islice, product
from types import MappingProxyType

import numpy as np

from .flow import READ, STORE, Access, Flow, ItemLoop
from .ir import (
    Assign,
    Atomic,
    Binary,
    Cast,
    Const,
    Dim,
    Expr,
    For,
    If,
    Intrinsic,
    Load,
    Math,
    Op,
    Param,
    Part,
    Select,
    Space,
    Stmt,
    Store,
    TensorRef,
    TileAssign,
    TileLoad,
    TileStore,
    Unary,
    Var,
    While,
)
from .reach import Numbers, Places, Reach, Rows, ends, gathered, laned, repeated
from .space import nested
from .trial_arithmetic import scrambled, whole, worked
from .updates import alike, changed
from .validity import bodies, children

PASSES = 5_000
SIZES = (11, 23, 47, 101, 211, 431, 863, 1_733, 3_467, 6_947, 27_803, 222_461, 1_779_761, 56_952_947)
TURNS = 64


class Trial:
    """The passes of the loops over items of a kernel on small lengths, all run at once with NumPy.

    Every length and argument is `size`, or what `turned` says for it. What only a launch knows, as an element of a
    tensor, is a number that is another for each place it is read from, and is marked as not the real one.

    begins: whether many passes stand for all those of a `range` loop where only a launch can tell how many there are.
    flows: what each block of the kernel hands on, by its id.
    fresh: numbers that tell apart what each loop and each atomic operation leaves.
    marks: the distances at which passes may come to one place again, of which `size` is more than twice the longest.
    most: about how many rows the trial may have, None where more than the ends of its loops matter.
    own: the names that count the passes of the loop over items that runs, none around it.
    places: the passes of each loop over items that it ran, a row for each axis.
    symbols: each length and argument that the trial met, and whether it is a length."""

    @contextmanager
    def within(self, rows: Rows) -> Generator[None]:
        """Run what follows in `rows`, and go back to the rows and the names of before."""
        saved = self.names, self.rows
        self.names, self.rows = dict(self.names), rows
        yield
        self.names, self.rows = saved

    def __init__(
        self,
        loops: Mapping[Expr, ItemLoop],
        marks: Collection[int],
        turned: Mapping[str, int],
        *,
        begins: bool = False,
        flows: Mapping[int, Flow] = MappingProxyType({}),
        most: int | None = None,
    ) -> None:
        self.begins, self.loops, self.marks, self.most, self.turned = begins, loops, marks, most, turned
        self.flows, self.fresh, self.inside = flows, count(), list[Reach]()
        self.names: dict[str, Numbers] = {}
        self.own = self.placing = frozenset[str]()
        self.places: dict[Expr, np.ndarray] = {}
        self.reached: dict[Expr, list[Reach]] = {}
        self.rows = Rows.of(1)
        self.size = next(each for each in SIZES if each > 2 * max(marks))
        self.symbols: dict[str, bool] = {}
        self.written = frozenset[tuple[str, ...]]()

    def along(self, low: Expr, high: Expr, step: int) -> Numbers:
        """Give each pass of a `range` loop a row of its own: the number that the loop counts to in it.

        Where only the ends of loops matter and they make about `most` rows, each row takes one end of this one."""
        first, last = self.number(low), self.number(high)
        start, stop = (self.rows.filled(whole(found)) for found, _ in (first, last))
        is_known = first[1] and last[1]
        some = np.full(start.shape, 3 * self.size if self.begins else 3)
        trips = np.maximum(0, -((start - stop) // step)) if is_known else some
        is_many = self.most is not None and 2 * trips.size > self.most
        take, turn = ends(trips, len(self.names)) if is_many else repeated(trips)
        self.rows = self.rows.taken(take)
        self.names = {
            name: (found if found.size == 1 else found[take], known) for name, (found, known) in self.names.items()
        }
        return start[take] + turn * step, is_known or (self.begins and first[1])

    def branch(self, test: Numbers, then: Sequence[Stmt], orelse: Sequence[Stmt]) -> None:
        """Run both arms, each where the test sends a row to it."""
        arms = [self.names, self.names]
        for arm, body in enumerate((then, orelse)):
            if body:
                with self.within(self.rows.where(test, holds=not arm)):
                    self.run(body)
                    arms[arm] = self.names
        holds = test[0].astype(bool, copy=False)
        for name in self.flows[id(then)].lasting | self.flows[id(orelse)].lasting:
            one, other = (arm.get(name) for arm in arms)
            if one is not None and other is not None and one is not other:
                one = np.where(holds, one[0], other[0]), test[1] and one[1] and other[1]
            if (found := one or other) is not None:
                self.names[name] = found

    def counted(self, loop: For) -> Iterator[Numbers]:
        """Count a `range` loop on, a pass at a time: whether there is one more."""
        first, last = self.number(loop.lo), self.number(loop.hi)
        for turn in count():
            place = first[0] + turn * loop.step
            self.names[loop.var.name] = place, first[1]
            yield place < last[0], first[1] and last[1]

    def enter(self, counts: Sequence[Expr], indexes: Sequence[Var], read: Collection[str] | None = None) -> list[int]:
        """Give each pass over items a row, all or some that tell of them, and say how many there are.

        read: the indexes that matter, where not all do. The first pass stands for all along the axis of another."""
        lengths = [max(0, int(np.max(self.number(each)[0]))) for each in counts]
        matters = [read is None or var.name in read for var in indexes]
        limit = int(PASSES ** (1 / max(1, sum(matters))))
        axes = [
            self.spread(each, limit) if own else np.arange(min(each, 1))
            for each, own in zip(lengths, matters, strict=True)
        ]
        places = [each.ravel() for each in np.meshgrid(*axes, indexing="ij")]
        self.rows = Rows.of(places[0].size)
        self.names |= {var.name: (place, True) for var, place in zip(indexes, places, strict=True)}
        return lengths

    def forget(self, body: tuple[Stmt, ...]) -> None:
        """Take the names that a loop assigns as unknown, where it is not known which pass left them."""
        for name in self.flows[id(body)].lasting - self.own:
            self.names[name] = self.unknown(f"{name} {next(self.fresh)}")

    def from_start(self, place: Numbers, length: str) -> Numbers:
        """A place along an axis of this length, counted from its end where it is below 0."""
        extent, _ = self.symbol(length, counts=True)
        return np.where(place[0] < 0, place[0] + extent, place[0]), place[1]

    def number(self, node: Expr) -> Numbers:
        """What `node` is in each row, and whether a launch of these lengths would find the same."""
        match node:
            case Dim(tensor=tensor, axis=axis):
                return self.symbol(length_of(tensor, axis), counts=True)
            case Param(path=path):
                return self.symbol(".".join(path))
            case Var(name=name):
                return self.names.get(name) or self.symbol(name)
            case Binary(op=Op.LAND | Op.LOR as op, lhs=lhs, rhs=rhs):
                left = self.number(lhs)
                right = self.only(left, rhs, holds=op is Op.LAND)
                both = np.logical_and if op is Op.LAND else np.logical_or
                return both(left[0], right[0]), left[1] and right[1]
            case Select(cond=cond, then=then, orelse=orelse):
                test = self.number(cond)
                first, second = self.only(test, then, holds=True), self.only(test, orelse, holds=False)
                return np.where(test[0], first[0], second[0]), test[1] and first[1] and second[1]
            case Load(tensor=tensor):
                axes = self.starts(node)
                self.reach(node, READ, axes)
                parts = [found for found, _ in axes]
                if tensor.path not in self.written and all(found.size == 1 and known for found, known in axes):
                    return self.symbol(f"{tensor.path}{[int(found[0]) for found in parts]}")
                return scrambled("".join(tensor.path), parts), False
            case TileLoad():
                self.reach(node, READ, self.starts(node))
            case Atomic(op=op, value=given):
                self.number(given)
                self.reach(node, alike(op), self.starts(node))
                return self.unknown(f"atomic {next(self.fresh)}")
        given = [self.number(each) for each in children(node)]
        parts, is_known = [found for found, _ in given], all(known for _, known in given)
        if (found := worked(node, parts, is_known=is_known)) is not None:
            return found, is_known
        return self.unknown(_salt(node), *parts)

    def only(self, test: Numbers, node: Expr, *, holds: bool) -> Numbers:
        """What `node` is, reached only in the rows where `test` holds, or where it does not."""
        with self.within(self.rows.where(test, holds=holds)):
            return self.number(node)

    def over(self, index: Var, loop: While) -> None:
        """Run a loop over items, the first time that the kernel holds it."""
        if index in self.reached:
            return
        found = self.loops[index]
        self.reached[index] = self.inside = []
        self.own = frozenset({index.name, *(var.name for var in found.indexes)})
        self.placing, self.written = self.flows[id(loop.body)].placing, self.flows[id(loop.body)].written
        with self.within(self.rows):
            lengths = self.enter(found.counts, found.indexes)
            self.places[index] = np.stack([self.names[var.name][0] for var in found.indexes])
            if self.rows.passes.size:
                self.forget(loop.body)
                if index not in found.indexes:
                    turns = [np.prod(lengths[axis + 1 :], dtype=np.int64) for axis in range(len(lengths))]
                    self.names[index.name] = turns @ self.places[index], True
                self.run(loop.body)
        self.inside, self.own, self.written = [], frozenset(), frozenset()
        self.forget(loop.body)

    def reach(self, node: Access, how: str, starts: Sequence[Numbers], held: np.ndarray | None = None) -> None:
        """Note which elements an access takes, where the loop changes the tensor, and what it stores.

        starts: the place that it begins at along each axis, in the shape of the rows or one for all of them."""
        if node.tensor.space is not Space.GLOBAL or node.tensor.path not in self.written:
            return
        axes: Places = (places := [(self.rows.filled(whole(found)), known) for found, known in starts])
        given, rows = self.rows.passes if held is None else self.rows.filled(held), self.rows
        if isinstance(node, TileLoad | TileStore):
            take, axes = laned(node.slices, places)
            given, rows = given[take], rows.taken(take)
        axes = [at and self.from_start(at, length_of(node.tensor, axis)) for axis, at in enumerate(axes)]
        self.inside.append(Reach(axes=axes, held=given, how=how, node=node, rows=rows))

    def repeat(self, loop: For) -> None:
        """Run a `range` loop, whose passes are more rows of the same pass over items.

        Around the loops over items it stands at one of its passes."""
        carried = (self.flows[id(loop.body)].carried - {loop.var.name}) & self.placing
        if not self.own:
            self.forget(loop.body)
            self.names.pop(loop.var.name, None)
            self.run(loop.body)
        elif carried and self.turns(loop.body, self.counted(loop)):
            return
        else:
            with self.within(self.rows):
                place = self.along(loop.lo, loop.hi, loop.step)
                if self.rows.passes.size:
                    self.forget(loop.body)
                    self.names[loop.var.name] = place
                    self.run(loop.body)
        self.forget(loop.body)

    def run(self, body: Sequence[Stmt]) -> None:
        """Run the statements of `body` in order, each in all its rows at once."""
        for each in body:
            match each:
                case Assign(var=var, value=given):
                    if var.name not in self.own:
                        self.names[var.name] = self.number(given)
                case Store():
                    self.store(each)
                case TileStore(value=given):
                    held, _ = self.number(given)
                    self.reach(each, STORE, self.starts(each), held)
                case If(cond=cond, then=then, orelse=orelse):
                    self.branch(self.number(cond), then, orelse)
                case For():
                    self.repeat(each)
                case While(items=Var() as index) if index in self.loops:
                    self.over(index, each)
                case While(cond=cond, body=inner):
                    if not self.turns(inner, (self.number(cond) for _ in count())):
                        self.forget(inner)
                        self.branch(self.number(cond), inner, ())
                        self.forget(inner)
                case TileAssign(var=var, value=given):
                    self.names[var.name] = self.unknown(_salt(given), self.number(given)[0])
                case _:
                    for given in children(each):
                        self.number(given)
                    for inner in bodies(each):
                        self.run(inner)

    def spread(self, count: int, limit: int) -> np.ndarray:
        """All of `count` passes in order, or about `limit` of them, in one axis of dtype int64.

        These are the first, the last, some between, and those around each distance of `marks`."""
        if count <= limit:
            return np.arange(count)
        part = np.arange(max(2, limit // 4))
        far = [each for each in self.marks if part.size < each < count][-part.size // 2 :]
        near = np.arange(2 * part.size // max(1, len(far)) + 1) - part.size // max(1, len(far))
        found = part, count - 1 - part, scrambled("", [part]) % count, np.add.outer(far, near).ravel()
        return np.unique(np.concatenate(found)).astype(np.int64)

    def starts(self, node: Access) -> list[Numbers]:
        """Where an access begins along each axis of its tensor."""
        index = [each.start for each in node.slices] if isinstance(node, TileLoad | TileStore) else node.index
        return [self.number(each) for each in index]

    def store(self, node: Store) -> None:
        """Note the element that a store takes, and which access reads that element for it to change."""
        starts, before, found = self.starts(node), len(self.inside), changed(node)
        held, _ = self.number(node.value)
        for at, each in enumerate(self.inside[before:], before):
            if found is not None and each.node == found[1]:
                self.inside[at] = replace(each, owner=node)
        self.reach(node, STORE, starts, held)

    def symbol(self, name: str, *, counts: bool = False) -> Numbers:
        """A number that a launch gives once: a length where `counts`, else any."""
        self.symbols[name] = counts
        return np.array([self.turned.get(name, self.size)]), True

    def turns(self, body: tuple[Stmt, ...], tests: Iterable[Numbers]) -> bool:
        """Run the passes of a loop in turn, each with what the last one left, while its test holds in a row.

        False where they are many or where only a launch can tell whether there is one more."""
        start = len(self.inside)
        for found, known in islice(tests, TURNS):
            if not known:
                return False
            if not np.any(found.astype(bool) & self.rows.may):
                self.inside[start:] = gathered(self.inside[start:])
                return True
            self.branch((found, True), body, ())
        return False

    def unknown(self, salt: str, *parts: np.ndarray) -> Numbers:
        """Numbers that the trial cannot tell, others in each pass, in the shape of the rows, dtype int64."""
        return scrambled(salt, [self.rows.passes, *parts]), False


def length_of(tensor: TensorRef, axis: int) -> str:
    """The name of a length in a trial."""
    return f"{'.'.join(tensor.path)}.shape[{axis}]"


def marked(given: Iterable[Expr]) -> Sequence[int]:
    """The distances at which passes may come to one place again, the longest last.

    They are the constants of what the passes compute, as in `i % 8`, `i & 7` or `i < 8`, and how many numbers a
    conversion or a shift leaves."""
    found = {1.0}
    for each in chain.from_iterable(map(nested, given)):
        match each:
            case Const(value=number):
                found.add(abs(number))
            case Cast() if each.dtype.is_int:
                found.add(2.0**each.dtype.bits)
            case Binary(op=Op.SHR, rhs=Const(value=shift)) if each.dtype.is_int:
                found.add(2.0 ** (each.dtype.bits - shift))
    return sorted(int(each) for each in found if 1 <= each < SIZES[-1] / 2)


def trials(run: Callable[[Mapping[str, int]], Trial], *, nothing: bool = False) -> Iterator[Trial]:
    """What `run` finds at lengths that differ in turn: the first with every length and argument alike.

    The lengths and arguments are those that the first met when the second is asked for.

    nothing: whether an argument may also be 0 or below, two differ at once, all but one be 1, or all be a multiple of
    a constant."""
    yield (first := run({}))
    names, size = first.symbols, first.size
    ends = {name: (1, 2 * size + 1, *((0, -1) if nothing and not names[name] else ())) for name in names}
    turns = [dict.fromkeys(names, size + 1), *({name: end} for name in names for end in ends[name])]
    if nothing:
        turns += [dict.fromkeys(names, 2 * mark) for mark in first.marks]
        turns += [dict.fromkeys(names, 1) | {name: size} for name in names]
        pairs = combinations(names, 2)
        turns += [{one: low, two: high} for one, two in pairs for low, high in product(ends[one], ends[two])]
    yield from map(run, turns)


def _salt(node: Expr) -> str:
    """What tells an operation from others on the same operands."""
    match node:
        case Math(fn=name) | Intrinsic(name=name) | Part(index=name) | Unary(op=name) | Binary(op=name):
            return str(name)
    return type(node).__name__
