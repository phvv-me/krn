"""The passes of a kernel that run at once, as its loop over `items` gives them."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

from ....compiler.ir import Op as Arith
from ...dataclass import node
from ..builder import Builder
from ..ops import Atomic, Binary, For, If, Load, Op, While
from ..regions import Kernel, Region, max_id, walk, without_unread
from ..types import Level
from ..values import Ids, Value
from .chunks import pure
from .exceptions import Kept
from .trips import Trips, handed, within

type Axes = tuple[list[Value], dict[Value, int]]


def _passes_in(region: Region) -> str | int | bool | None:
    """The name that every `while` of a region gives its passes, None where there is none."""
    names = {dict(op.attrs).get("items") for op in walk(region) if isinstance(op, While)}
    return names.pop() if len(names) == 1 else None


@node
class ItemPasses:
    """What every pass finds made, the name of a pass, and what it does.

    before: the operations that compute alike in every thread.
    index: the value that counts the passes, None for a kernel of one pass.
    loop: the loop of a kernel of one thread whose trips are the passes, None where `items` gives them.
    count: how many passes `items` gives."""

    before: tuple[Op, ...]
    body: tuple[Op, ...]
    index: Value | None = None
    loop: For | None = None
    count: Value | None = None

    @classmethod
    def of(cls, kernel: Kernel) -> ItemPasses:
        """The passes of `kernel`, which a loop over `items` that ends its body gives, or its one pass.

        Such a loop may stand in both arms of a branch, which chooses how a thread names its passes."""
        *before, last = kernel.body.ops
        while isinstance(last, If) and (named := _passes_in(last.then)) and named == _passes_in(last.orelse):
            *more, last = [op for op in last.orelse.ops if not op.terminator]
            before += more
        if not isinstance(last, While) or _passes_in(Region((), (last,))) is None:
            return cls((), kernel.body.ops)
        if not all(map(pure, before)):
            raise Kept("its loop over `items` is not all that it does")
        test = next((op for op in last.cond.ops if isinstance(op, Binary) and op.op is Arith.LT), None)
        counter, passed = last.cond.args[0], handed(last.cond)[0]
        if len(last.inits) != 1 or test is None or test.lhs != counter or passed not in test.results:
            raise Kept("its loop over `items` is not one counted loop")
        inside = [op for op in last.cond.ops if op is not test and not op.terminator]
        return cls((*before, *inside), last.body.ops[:-1], last.body.args[0], None, test.rhs)

    @staticmethod
    def _axes(trips: Trips, ops: Sequence[Op], index: Value, count: Value) -> Axes | None:
        """The count of each axis of `index`, and the axis that each of its quotients and remainders counts.

        None where they spell no axes, or another operation of `ops` takes a quotient that counts none."""
        below, sizes = ItemPasses._digits(trips, ops, index)
        weights = {size: below[value] for value, size in reversed(sizes.items())}
        inner = sorted(weights, key=lambda size: -weights[size].total())
        whole, rest = trips.factors(count), Counter(inner)
        places = {
            value: 1 + inner.index(sizes[value]) if value in sizes else 0
            for value, weight in below.items()
            if value in sizes or weight == rest
        }
        others = [op for op in within(ops) if op.results and not op.terminator and op.results[0] not in below]
        used = any(value in below and value not in places for op in others for value in op.operands())
        in_turn = all(weights[size] == Counter(inner[place:]) for place, size in enumerate(inner, 1))
        spelled = in_turn and not used and rest <= whole and (whole - rest).total() == 1
        return ([*(whole - rest), *inner], places) if sizes and spelled else None

    @staticmethod
    def _digits(
        trips: Trips, ops: Sequence[Op], index: Value
    ) -> tuple[dict[Value, Counter[Value]], dict[Value, Value]]:
        """The factors that divide `index` before each quotient and remainder, and the size of each remainder."""
        cuts, below = [op for op in ops if isinstance(op, Binary)], {index: Counter[Value]()}
        below |= {op.results[0]: trips.factors(op.rhs) for op in cuts if op.op is Arith.DIV and op.lhs == index}
        left = [op for op in cuts if op.op is Arith.MOD and op.lhs in below]
        below |= {op.results[0]: below[op.lhs] for op in left}
        return below, {op.results[0]: trips.same.get(op.rhs, op.rhs) for op in left}

    @staticmethod
    def _nest(kernel: Kernel, index: Value, trip: Sequence[Op], axes: Axes) -> tuple[Op, ...]:
        """The loops over `axes`, one inside another, around what of `trip` does not work out their counters."""
        b, (counts, places) = Builder(Ids(max_id(kernel) + 1)), axes
        counters = [b.value(index.type, "i") for _ in counts]
        names = {value: counters[place] for value, place in places.items()}
        body = [
            op.remap(lambda value: names.get(value, value))
            for op in trip
            if places.keys().isdisjoint(op.results) and (index in places or index not in op.operands())
        ]
        zero, one = b.const(0, index.type), b.const(1, index.type)
        for counter, count in zip(reversed(counters), reversed(counts), strict=True):
            body = [For(Level.SERIAL, zero, count, one, (), Region((counter,), tuple(body)))]
        return *b.current, *body

    def in_one_thread(self, kernel: Kernel) -> Kernel | None:
        """`kernel` as plain loops, one an axis of its `items`, where all that it does is to update elements.

        Its passes may run in any order, so one thread may run them one after another; None where they store."""
        index, count = self.index, self.count
        updates = all(pure(op) or op.terminator or isinstance(op, Atomic | For | If) for op in within(self.body))
        if index is None or count is None or not updates:
            return None
        trips, kept = Trips(kernel), without_unread(Region((), self.body), set(), may_go=pure).ops
        before, inside, late = [*self.before], list[Op](), {index}
        for op in kept:
            if pure(op) and not isinstance(op, Load) and late.isdisjoint(op.operands()):
                before.append(op)
            else:
                inside.append(op)
                late.update(op.results)
        ready = {value for op in before for value in op.results}.union(kernel.params)
        spelled = self._axes(trips, inside, index, count)
        axes = spelled if spelled is not None and ready.issuperset(spelled[0]) else ([count], {index: 0})
        return replace(kernel, body=Region(kernel.body.args, (*before, *self._nest(kernel, index, inside, axes))))
