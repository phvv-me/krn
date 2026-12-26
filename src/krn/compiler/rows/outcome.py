from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ..dtypes import PY_INT, U1
from ..ir import Binary, Cast, Const, Expr, For, Load, Math, Op, Reduction, Select, TileLoad, TileStore, Var, While
from .constants import EXTREMES, JOINS, NEUTRAL
from .exceptions import Kept
from .forms import apart, choice, rival, term
from .one_pass import Counted
from .terms import Place, as_type, nodes, reads, simple, swaps

if TYPE_CHECKING:
    from .loops import RowLoops

MIRRORED = {Op.GT: Op.LT, Op.GE: Op.LE, Op.LT: Op.GT, Op.LE: Op.GE}
ORDERS = {
    Op.GT: (Reduction.MAX, True),
    Op.GE: (Reduction.MAX, False),
    Op.LT: (Reduction.MIN, True),
    Op.LE: (Reduction.MIN, False),
}


class Outcome:
    """What the loop `written` leaves, read from what one pass of it leaves as `statement` spells it.

    after: what a pass leaves in each local, and in each element that all passes change.
    counts: whether something reads what the loop counted to.
    first: what the passes count from.
    held: what a local or an element is known to hold before the loop.
    leaves: whether a pass is the last one, None for a loop that runs to its end.
    recurring: the locals that a pass works out from what the one before it left.
    replaced: the elements that the statements before the loop store and the loop stores again.
    rows: what a pass stores into an element of its own.
    sources: what the first pass finds in a local that holds the element that the pass before stored.
    turned: whether the passes are counted from the last one to the first.
    wanted: the locals and the elements whose last value matters."""

    def __init__(self, around: RowLoops, statement: For | While, written: For | While, *, turned: bool) -> None:
        self.around, self.owner, self.span, self.turned = around, around.owner, statement.span, turned
        loop = Counted.of(statement, around.held)
        self.loop = loop = loop.turned() if turned else loop
        left, self.leaves = loop.after.held, loop.leaves
        elements, set_here = [each for each in left if isinstance(each, Load)], {loop.index, *left}
        self.rows = {each: left[each] for each in elements if not reads(*each.index).isdisjoint(set_here)}
        self.after: dict[Place, Expr] = {each: left[each] for each in left if isinstance(each, Var)}
        self.after |= {each: left[each] for each in elements if each not in self.rows}
        self.after = {each: self._left_by_last(each, value) for each, value in self.after.items()}
        self.held, self.sources = {**around.held}, dict[Place, Expr]()
        needed = around.outliving((loop.index, *self.after), written)
        self.counts = loop.index in needed
        self._settle(needed)

    def _agree(self, one: Expr | None, other: Expr) -> bool:
        """Whether both are the same as far as the capture knows."""
        return one is not None and self.around.known(one) == self.around.known(other)

    def _before(self, value: Expr) -> Expr:
        """`value` as the pass before this one computes it."""
        index = self.loop.index
        return self.at(value, Binary(index.type, Op.SUB, index, Const(index.type, 1, span=self.span), span=self.span))

    def _carry_elements(self) -> None:
        """Take the element that the pass before this one stored as a local that it left: `out[i, j - 1]`."""
        loads = self._loads()
        for place in [*self.rows]:
            last = self._before(place)
            past = [each for each in loads if each.tensor == place.tensor and each.index != place.index]
            if past and all(self._agree(each, last) for each in past):
                var, first = Var(last.type, self.owner.fresh("_before"), span=self.span), self.at(last, self.loop.first)
                self._write(dict.fromkeys(past, var))
                self.after[var] = self.rows[place]
                self.held[var] = self.sources[var] = self.held.get(first, first)

    def _carry_on(self) -> bool:
        """Whether a pass finds what the one before left, no total, which is then written as what it was."""
        carried = False
        while fixed := [var for var in self.mattering() if var in self.beside(var) and self._is_fixed(var)]:
            self._write({var: self._left_before(var) for var in fixed})
            carried = True
        return carried

    def _check_places(self) -> None:
        """Keep a loop whose passes read what others leave, unless it is a total or the best so far."""
        stored = {each.tensor: each.index for each in (*self.rows, *self.after) if isinstance(each, Load)}
        crossed = any(stored.get(each.tensor, each.index) != each.index for each in self._loads())
        values = [*self.after.values(), *self.rows.values(), *self._decides()]
        crossed |= any(isinstance(each, TileLoad) and each.tensor in stored for each in nodes(*values))
        shared = any(not self.owner.is_own(each.index) for each in self.rows if each in self.loop.after.guarded)
        found = reads(*(self.after[var] for var in self.mattering()), *self.rows.values()) & self.after.keys()
        if crossed or shared or found - {*self.recurring} or (self.rows and self.leaves is not None):
            raise Kept

    def _decides(self) -> tuple[Expr, ...]:
        """The test that tells the last pass, nothing for a loop that runs to its end."""
        return () if self.leaves is None else (self.leaves,)

    def _given(self, var: Place) -> tuple[Reduction | None, Expr | None]:
        """How the passes combine into `var`, None where it is the better of two values, and what each gives."""
        given = rival(self.after[var], var)
        return (None, given) if given is not None else self.summed(var) or (None, None)

    def _is_best(self, best: Expr, given: Expr, var: Place, then: Expr) -> bool:
        """Whether `best` is the best `given` so far, in a local or in the element that `var` points at."""
        counts = all(isinstance(each, Cast) or each == self.loop.index for each in nodes(then))
        if best in self.recurring:
            return best not in reads(given)
        return counts and self.at(given, var) == best and reads(given).isdisjoint(self.after)

    def _is_fixed(self, var: Place) -> bool:
        """Whether a pass leaves in `var` what no other pass decides."""
        return reads(self.after[var]).isdisjoint(self.after)

    def _left_before(self, var: Place) -> Expr:
        """What the pass before left in `var`, which the first pass has to find there too."""
        value, start = self.after[var], self.held.get(var)
        if isinstance(start, Const) and isinstance(value, Const):
            opens = Binary(U1, Op.EQ, self.loop.index, self.loop.first, span=self.span)
            return simple(Select(value.type, opens, start, value, span=self.span))
        last = self._before(value)
        if not self._agree(start, self.at(last, self.loop.first)):
            raise Kept
        return last

    def _left_by_last(self, var: Place, value: Expr) -> Expr:
        """What a pass leaves in `var`, which the last pass finds as it was before the loop where no other sets it."""
        match value:
            case Select(cond=cond, then=then, orelse=orelse) if (
                cond == self.leaves and orelse == var and (isinstance(var, Var) and var in reads(then))
            ):
                return replace(value, then=swaps({var: self.around.hold(var)})(then))
        return value

    def _loads(self) -> list[Load]:
        """The elements that a pass reads."""
        return [each for each in nodes(*self.after.values(), *self.rows.values()) if isinstance(each, Load)]

    def _opening(self) -> tuple[Expr, list[Expr]]:
        """What the loop counts from, and which elements stored before it the loop stores again.

        That is one less than written where that pass would find and store what the loop starts from."""
        first = self.loop.first
        if len(self.recurring) != 1 or self.leaves is not None or not isinstance(first, Const):
            return first, []
        (var,), before = self.recurring, Const(first.type, first.value - 1, span=first.span)
        kind, given = self._given(var)
        opened = [self.at(each, before) for each in self.rows]
        starts = [next((held for at, held in self.held.items() if self._agree(at, each)), None) for each in opened]
        if given is None or any(stored is not self.after[var] for stored in self.rows.values()):
            return first, []
        if not all(self._agree(each, self.at(given, before)) for each in (self.held.get(var), *starts)):
            return first, []
        if kind is not None:
            self.held[var] = as_type(var.dtype, Const(PY_INT, NEUTRAL[kind], span=self.span))
        return before, opened

    def _opens(self, value: Expr) -> Expr | None:
        """What `value` is in the first pass, where that is the case it tells apart."""
        match value:
            case Select(cond=Binary(op=Op.EQ, lhs=lhs, rhs=rhs), then=then):
                return then if lhs == self.loop.index and rhs == self.loop.first else None
        return None

    def _settle(self, needed: Collection[Place]) -> None:
        """Take what a pass finds of the others as what they left, and tell which locals then matter."""
        if not self.turned:
            self._carry_elements()
        if self.around.nested:
            needed = {*needed, *(reads(*self.after.values(), *self.rows.values()) & self.after.keys())}
        self.wanted = [var for var in self.after if isinstance(var, Load) or var in needed]
        carried = self._carry_on()
        self.recurring = [var for var in self.mattering() if var in reads(self.after[var])]
        stored = {each.tensor for each in self.owner.out if isinstance(each, TileStore)}
        reads_back = any(isinstance(each, Load) and each.tensor in stored for each in nodes(*self.rows.values()))
        searches = self.counts and self.leaves is not None
        found = searches or self.recurring or carried or reads_back or (self.rows and self.around.shared)
        if not found or (self.turned and (carried or self.counts)):
            raise Kept
        self._check_places()
        self.first, self.replaced = (self.loop.first, []) if self.turned else self._opening()

    def _write(self, taken: Mapping[Expr, Expr]) -> None:
        """Replace in all that a pass leaves the locals and the elements that `taken` names."""
        written = swaps(taken)
        self.after = {var: written(value) for var, value in self.after.items()}
        self.rows = {place: written(value) for place, value in self.rows.items()}

    def at(self, value: Expr, place: Expr) -> Expr:
        """`value` as the pass that counts `place` computes it."""
        return swaps({self.loop.index: place})(value)

    def beside(self, var: Place) -> list[Expr]:
        """What the loop computes apart from the last of `var`, which is there where something reads it."""
        others = (self.after[each] for each in self.mattering() if each != var)
        return nodes(*others, *self._decides(), *self.rows.values(), without=self.after[var])

    def contest(self, cond: Expr, var: Place, then: Expr) -> tuple[Expr, Expr, Reduction, bool] | None:
        """What `cond` compares, with which best, whether the largest or smallest wins, and if the first does.

        var: what a pass sets to `then` where `cond` holds."""
        match cond:
            case Binary(op=Op.LAND, lhs=lhs, rhs=rhs):
                sides = [mine for mine, other in ((lhs, rhs), (rhs, lhs)) if var not in reads(other)]
                return next((found for each in sides if (found := self.contest(each, var, then)) is not None), None)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in ORDERS:
                for given, best, order in ((lhs, rhs, op), (rhs, lhs, MIRRORED[op])):
                    if self._is_best(best, given, var, then):
                        return given, best, *ORDERS[order]
        return None

    def extreme(self, value: Expr, var: Place) -> Reduction | None:
        """Whether `value` is the larger or the smaller of `var` and what a pass finds, None for neither."""
        match value:
            case Math(fn=fn, args=(one, other)) if fn in EXTREMES and (parts := apart(var, one, other)) is not None:
                same = parts[0] == var or self.extreme(parts[0], var) is EXTREMES[fn]
                return EXTREMES[fn] if same else None
            case Select(cond=cond, then=then, orelse=orelse) if var not in reads(cond):
                kinds = {self.extreme(each, var) for each in (then, orelse) if each not in (var, self._opens(value))}
                return kinds.pop() if len(kinds) == 1 else None
        if (chosen := choice(value, var)) is None or (contest := self.contest(chosen[0], var, chosen[1])) is None:
            return None
        return contest[2] if contest[:2] == (chosen[1], var) else None

    def mattering(self) -> list[Place]:
        """The locals that decide what the loop leaves."""
        seen: set[Place] = set()
        pending = {*self.wanted, *reads(*self._decides(), *self.rows.values())}
        while pending:
            if (var := pending.pop()) in self.after and var not in seen:
                seen.add(var)
                pending |= reads(self.after[var])
        return [var for var in self.after if var in seen]

    def opened(self, var: Place) -> Expr | None:
        """What each pass finds for `var`, where the first one finds the start or needs none."""
        value = self.after[var]
        if (given := rival(value, var)) is not None:
            return given if self._agree(self.held.get(var), self.at(given, self.first)) else None
        match value:
            case Select(then=then, orelse=Math(args=args)) if self._opens(value) == then and {*args} == {var, then}:
                return then
        return None

    def summed(self, var: Place) -> tuple[Reduction, Expr] | None:
        """How the passes combine into the total `var`, and what each gives it, None where it is no total."""
        found = [(kind, given) for kind in JOINS if (given := term(self.after[var], var, kind)) is not None]
        if not found or not self.around.ordered or var.dtype.is_int or var.dtype == PY_INT:
            return found[0] if found else None
        if self.around.compared:
            self.around.count(self.loop.stop)
        raise Kept
