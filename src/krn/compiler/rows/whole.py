from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import reduce
from math import inf
from typing import TYPE_CHECKING

from ..dtypes import I32, PY_INT, U1
from ..ir import (
    Assign,
    Binary,
    Cast,
    Const,
    Expr,
    Load,
    Op,
    Reduction,
    Scan,
    ScanOp,
    Select,
    Store,
    TileStore,
    Var,
)
from ..validity import children
from .constants import JOINS, NEUTRAL
from .exceptions import Kept
from .forms import choice
from .outcome import Outcome
from .row import Row
from .terms import Place, as_type, conjuncts, nodes, reads, simple, swaps

if TYPE_CHECKING:
    from .loops import RowLoops

SCANS = {Reduction.SUM: ScanOp.ADD, Reduction.PROD: ScanOp.MUL}


class Whole:
    """One loop taken whole.

    starts: what a local holds before the loop, for each that something here reads there.
    tops: the largest or smallest value of a local in the end, for each that the passes look for one."""

    def __init__(self, around: RowLoops, left: Outcome) -> None:
        self.around, self.left, self.out, self.span = around, left, around.owner.out, left.span
        self.row = Row(around, left.loop, left.recurring, left.first)
        self.row.expects(*(left.after[var] for var in left.mattering()), *left.rows.values())
        self.row.uses.update(map(id, left.rows.values()))
        self.starts: dict[Place, Expr] = {}
        self.tops: dict[Place, Var] = {}

    def _check(self) -> None:
        """Make the checks that no count decides once, and none for an index that stays in its axis."""
        checks = self.left.loop.after.checks
        self.out += [each for each in checks if not self.row.moves(each.cond)]
        if not all(self._is_inside(each.cond) for each in checks if self.row.moves(each.cond)):
            raise Kept

    def _deciding(self, cond: Expr, then: Expr, var: Place) -> tuple[Expr, bool] | None:
        """Which passes may set `var` to `then`, and whether the first of them does or the last."""
        leaves = self.left.leaves
        if leaves not in (None, cond):
            raise Kept
        if self._is_settled(cond):
            return cond, leaves is not None
        if leaves is None and (rest := self._once(cond)) is not None:
            return rest, True
        if leaves is not None or (contest := self.left.contest(cond, var, then)) is None:
            return None
        return self._winning(cond, var, contest), contest[3]

    def _ended(self) -> Expr:
        """What the loop counted to: its end, or the pass that left it."""
        index, leaves = self.row.index, self.left.leaves
        stop = as_type(index.dtype, self.left.loop.stop)
        if leaves is None:
            return stop
        if not self._is_settled(leaves):
            raise Kept
        found, count = self._pass_where(leaves, first=True)
        return Select(index.type, found, as_type(index.dtype, count), stop, span=self.span)

    def _extreme(self, var: Place) -> Expr | None:
        """The largest or smallest value of `var` in the end, None where the passes do not look for one."""
        value = self.left.after[var]
        if (found := self._opened(value, var)) is not None:
            return found
        if self.left.leaves is not None or (kind := self.left.extreme(value, var)) is None:
            return None
        if var not in self.tops:
            term = self.left.opened(var)
            operand = swaps({var: self._start(var)})(value) if term is None else term
            self.tops[var] = self.around.hold(self.row.fold(kind, operand, var.dtype))
        return self.tops[var]

    def _final(self, var: Place) -> Expr:
        """What `var` holds after the loop."""
        read = reads(value := self.left.after[var])
        if var not in read:
            if self.left.leaves is not None or not read.isdisjoint(self.left.recurring):
                raise Kept
            last = self.row.first + (0 if self.left.turned else self.row.extent - 1)
            return self.left.at(value, Const(self.row.index.type, last, span=self.span))
        for found in (self._extreme, self._picked, self._total):
            if (last := found(var)) is not None:
                return last
        raise Kept

    def _is_inside(self, cond: Expr) -> bool:
        """Whether `cond` finds an index outside its axis, and neither the first nor the last pass has one."""
        match cond:
            case Binary(op=Op.LOR, lhs=Binary(op=Op.LT, lhs=place), rhs=Binary(op=Op.GE, lhs=same)) if place == same:
                ends = [Const(PY_INT, self.row.first + past, span=self.span) for past in (0, self.row.extent - 1)]
                outside = any(self.row.count(self.left.at(cond, end)) != 0 for end in ends)
                return self.row.missing is not None or not outside
        return False

    def _is_settled(self, value: Expr) -> bool:
        """Whether each pass knows `value`, of what the others leave the running totals alone."""
        if id(value) in self.row.done or value in self.row.tiles:
            return True
        return value not in self.left.recurring and all(map(self._is_settled, children(value)))

    def _joined(self, kind: Reduction, var: Place, start: Expr, given: Expr) -> Expr:
        """`given`, which the passes add up to, joined to `start` where `var` does not start from nothing."""
        known = self.left.held.get(var)
        if isinstance(known, Const) and known.value == NEUTRAL[kind]:
            return given
        return Binary(given.type, JOINS[kind], start, given, span=self.span)

    def _once(self, cond: Expr) -> Expr | None:
        """The rest of `cond` where one part of it lets a pass act until the first one does, None for no such part.

        That part reads a local alone which only those passes set, and to a value for which it does not hold."""
        parts, recurring = conjuncts(cond), self.left.recurring
        gates = [each for each in parts if not reads(each).isdisjoint(recurring)]
        read = reads(*gates) & {*recurring}
        if len(gates) != 1 or len(read) != 1:
            return None
        (gate,), (flag,) = gates, read
        own = choice(self.left.after[flag], flag)
        if own is None or own[0] != cond or not self._shuts(gate, flag, own[1]):
            return None
        opened = [swaps({flag: self._start(flag)})(gate) if each is gate else each for each in parts]
        return reduce(lambda one, other: simple(Binary(U1, Op.LAND, one, other, span=self.span)), opened)

    def _opened(self, value: Expr, var: Place) -> Expr | None:
        """The best of what some passes find, where a flag tells the first of them, None for any other `value`."""
        match value:
            case Select(cond=cond, then=Select(cond=Var() as opens, then=given, orelse=other), orelse=same) if (
                same == var and opens in self.left.recurring and reads(cond, given).isdisjoint(self.left.recurring)
            ):
                kind, start = self.left.extreme(other, var), self._start(opens)
            case _:
                return None
        flips = choice(self.left.after[opens], opens) == (cond, Const(U1, value=False, span=self.span))
        if kind is None or not flips or start != Const(U1, value=True, span=self.span):
            return None
        bits = given.dtype.bits - int(given.dtype.signed)
        ends = (-inf, inf) if given.dtype.is_float else (-(1 << bits) if given.dtype.signed else 0, (1 << bits) - 1)
        worst = Const(given.type, ends[kind is Reduction.MIN], span=self.span)
        top = self.row.fold(kind, simple(Select(given.type, cond, given, worst, span=self.span)), var.dtype)
        return Select(var.type, self._final(opens), self._start(var), top, span=self.span)

    def _pass_where(self, cond: Expr, *, first: bool) -> tuple[Expr, Expr]:
        """Whether `cond` holds in any pass, and the count of the first or the last where it does."""
        first = first is not self.left.turned
        none = Const(I32, self.row.first + self.row.extent if first else self.row.first - 1, span=self.span)
        hits = Select(none.type, cond, as_type(I32, self.row.index), none, span=self.span)
        place = self.around.hold(self.row.fold(Reduction.MIN if first else Reduction.MAX, hits, I32))
        found = Binary(U1, Op.NE, place, none, span=self.span)
        return found, Select(I32, found, place, Const(I32, self.row.first, span=self.span), span=self.span)

    def _picked(self, var: Place) -> Expr | None:
        """What the pass that decides leaves in `var`, None where no one pass does.

        It is the first or last whose condition holds, or that finds the best value."""
        chosen = choice(self.left.after[var], var)
        if chosen is None or not reads(chosen[1]).isdisjoint(self.left.recurring):
            return None
        then, start = chosen[1], self._start(var)
        if (deciding := self._deciding(*chosen, var)) is None:
            return None
        cond, first = deciding
        if not self.row.moves(then):
            count, none = self.row.fold(Reduction.SUM, as_type(I32, cond), I32), Const(I32, 0, span=self.span)
            return Select(var.type, Binary(U1, Op.NE, count, none, span=self.span), then, start, span=self.span)
        found, count = self._pass_where(cond, first=first)
        return Select(var.type, found, self.left.at(then, as_type(self.row.index.dtype, count)), start, span=self.span)

    def _running(self, var: Place) -> None:
        """Note what `var` holds in each pass, for a total that other things read on the way."""
        value, beside = self.left.after[var], self.left.beside(var)
        passing = var in beside
        if (not passing and all(each is not value for each in beside)) or (summed := self.left.summed(var)) is None:
            return
        if self.left.turned:
            raise Kept
        kind, term = summed
        tile = as_type(var.dtype, self.row.tile(term))
        scan = Scan(tile.type, tile, axis=0, op=SCANS[kind], exclusive=passing, span=self.span)
        held = self.around.hold(self._joined(kind, var, self._start(var), scan))
        if passing:
            self.row.tiles[var] = held
        else:
            self.row.done[id(value)] = value, held

    def _shuts(self, gate: Expr, flag: Place, value: Expr) -> bool:
        """Whether `gate` does not hold once a pass has set `flag` to `value`, a constant or the count itself."""
        ends = [Const(PY_INT, self.row.first + past, span=self.span) for past in (0, self.row.extent - 1)]
        left = [self.left.at(value, end) for end in ends]
        if any(self.row.count(swaps({flag: each})(gate)) != 0 for each in left):
            return self.row.missing is not None
        match gate:
            case Binary(op=Op.EQ, lhs=lhs, rhs=rhs) if self.row.moves(value):
                sought = self.row.count(rhs if lhs == flag else lhs)
                return sought is not None and not self.row.first <= sought < self.row.first + self.row.extent
        return all(isinstance(each, Cast | Const) or each == self.row.index for each in nodes(value))

    def _start(self, var: Place) -> Expr:
        """What `var` holds before the loop."""
        if var not in self.starts:
            known = self.left.held.get(var)
            held = known if isinstance(known, Const) else self.around.hold(self.left.sources.get(var, var))
            self.starts[var] = held
        return self.starts[var]

    def _store(self, rows: Sequence[TileStore], finals: Mapping[Place, Expr]) -> None:
        """Emit what the loop leaves: `finals` in the locals and the elements, and `rows`."""
        hold = self.around.hold
        ended = {var: hold(last) if rows else last for var, last in finals.items() if isinstance(var, Load)}
        self.out += [Assign(var, last, span=self.span) for var, last in finals.items() if isinstance(var, Var)]
        tiles = [hold(each.value) if len(rows) > 1 else each.value for each in rows]
        for each, tile in zip(rows, tiles, strict=True):
            self.out.append(replace(each, value=as_type(each.tensor.type.dtype, tile)))
        self.out += [Store(var.tensor, var.index, last, span=self.span) for var, last in ended.items()]

    def _total(self, var: Place) -> Expr | None:
        """The total `var` after the last pass, None where it is no total."""
        if self.left.leaves is not None or (summed := self.left.summed(var)) is None:
            return None
        kind, term = summed
        return self._joined(kind, var, self.left.sources.get(var, var), self.row.fold(kind, term, var.dtype))

    def _winning(self, cond: Expr, var: Place, contest: tuple[Expr, Expr, Reduction, bool]) -> Expr:
        """Whether a pass finds the best value of the `contest` that `cond` decides."""
        term, best, kind, _ = contest
        if isinstance(best, Var | Load) and best in self.left.recurring:
            top, begun = self._extreme(best), swaps({best: self._start(best)})(cond)
            if top is None or choice(self.left.after[best], best) != (cond, term):
                raise Kept
        else:
            begun = swaps({var: self._start(var)})(cond)
            begin = Select(term.type, begun, term, self.left.at(term, self._start(var)), span=self.span)
            top = self.around.hold(self.row.fold(kind, begin, term.dtype))
        return Binary(U1, Op.LAND, begun, Binary(U1, Op.EQ, term, top, span=self.span), span=self.span)

    def emit(self) -> dict[Expr, Expr]:
        """Emit what stands for the loop, and give the constants that it leaves."""
        self._check()
        for var in self.left.recurring:
            self._running(var)
        rows = [
            TileStore(at.tensor, self.row.window(at.tensor, at.index), self.row.tile(value), span=self.span)
            for at, value in self.left.rows.items()
        ]
        finals = {var: self._final(var) for var in self.left.wanted}
        finals |= {self.row.index: self._ended()} if self.left.counts else {}
        if self.row.missing is not None:
            raise self.row.missing
        for load in (*self.left.replaced, *(each for each in finals if isinstance(each, Load))):
            self.around.drop(load, finals.values())
        self._store(rows, finals)
        self.around.owner.tiled = True
        return {var: last for var, last in finals.items() if isinstance(var, Var) and isinstance(last, Const)}
