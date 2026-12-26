"""What the trips of a loop have in common: the elements that they reach, and the totals that they hand on."""

from collections import Counter, defaultdict
from collections.abc import Container, Iterable, Iterator, Sequence, Set
from dataclasses import replace
from functools import cached_property
from itertools import chain

from ....compiler.contract import ReductionOrder
from ....compiler.dtypes import Arithmetic, Dtype
from ....compiler.ir import Fn
from ....compiler.ir import Op as Arith
from ....facts.targets import Target
from ....frontend.atomic import AtomicOp, Strategy, plan
from ..ops import (
    Atomic,
    Binary,
    Cast,
    CombineOp,
    Const,
    For,
    If,
    Index,
    Load,
    MakeView,
    Math,
    Op,
    Select,
    Store,
    TileLoad,
    TileStore,
    Unary,
)
from ..regions import Kernel, Region, region_values, walk
from ..types import TileType, element
from ..values import Value
from .exceptions import Kept
from .joins import Join

ADDS = {Arith.ADD: 1, Arith.WADD: 1, Arith.SUB: -1, Arith.WSUB: -1}
EXTREMES = {Fn.MAXIMUM: CombineOp.MAX, Fn.MINIMUM: CombineOp.MIN}
GREATER = {Arith.GT: True, Arith.GE: True, Arith.LT: False, Arith.LE: False}
LAST = frozenset({AtomicOp.CAS, AtomicOp.DEC, AtomicOp.EXCH, AtomicOp.INC})
PRODUCTS = (Arith.MUL, Arith.WMUL)
SUMS = (Arith.ADD, Arith.WADD)
JOINS = {
    **dict.fromkeys(SUMS, CombineOp.ADD),
    **dict.fromkeys(PRODUCTS, CombineOp.MUL),
    **dict.fromkeys((Arith.AND, Arith.LAND), CombineOp.AND),
    **dict.fromkeys((Arith.OR, Arith.LOR), CombineOp.OR),
    Arith.XOR: CombineOp.XOR,
}
NUMBERS = (Binary, Cast, Const, Index, Math, Select, Unary)
ROUNDED = frozenset({CombineOp.ADD, CombineOp.MUL})

type Access = Load | Store | Atomic | TileLoad | TileStore
type Changes = dict[Value, tuple[Join, Value]]
type Sum = Counter[Value | None]
type Way = tuple[Join, Value, Value]


def handed(region: Region) -> tuple[Value, ...]:
    """The values that a region ends by handing on."""
    last = region.ops[-1] if region.ops else None
    return last.operands() if last is not None and last.terminator else ()


def holds_update(op: Op) -> bool:
    return any(isinstance(each, Atomic | Store) for each in within((op,)))


def within(ops: Iterable[Op]) -> Iterator[Op]:
    """Each of `ops`, and every operation inside it."""
    return walk(Region((), tuple(ops)))


def _scaled(total: Sum, times: int) -> Sum:
    return Counter({part: times * count for part, count in total.items()})


class Trips:
    """What each loop of a kernel reaches and hands on, read from its operations."""

    @cached_property
    def same(self) -> dict[Value, Value]:
        """The first value of each computation, which stands for every other that computes the same."""
        first, same = dict[Op, Value](), dict[Value, Value]()
        for op in self.ops:
            if isinstance(op, NUMBERS) or (isinstance(op, Load) and op.ptr not in self.stored):
                key = replace(op.map_operands(lambda value: same.get(value, value)), results=(), attrs=())
                same[op.results[0]] = first.setdefault(key, op.results[0])
        return same

    @cached_property
    def sources(self) -> dict[Value, tuple[Value, ...]]:
        """What each value is worked out from: operands, what branches hand on, and what a loop starts from."""
        found: dict[Value, tuple[Value, ...]] = {}
        for op in self.ops:
            inner = (value for region in op.regions() for value in handed(region))
            found |= dict.fromkeys(op.results, (*op.operands(), *inner))
            if isinstance(op, For):
                found |= dict(zip(op.body.args[1:], zip(op.inits, handed(op.body), strict=True), strict=True))
        return found

    def __init__(self, kernel: Kernel) -> None:
        contract = kernel.contract
        self.any_order = contract is None or contract.reduction_order is ReductionOrder.ROUTINE
        self.ops = [*walk(kernel.body)]
        self.guards = {
            each.index: op
            for op in self.ops
            if isinstance(op, If) and not op.orelse.ops
            for each in op.then
            if isinstance(each, Store)
            and all(other is each or isinstance(other, (*NUMBERS, Load)) for other in op.then)
        }
        self.made = {result: op for op in self.ops for result in op.results}
        self.target = None if kernel.target is None else Target.of(kernel.target)
        self.tensors = {op.results[0]: op.ptr for op in self.ops if isinstance(op, MakeView)}
        self.stored = {self._tensor(op) for op in self.ops if isinstance(op, Store | Atomic | TileStore)}
        self.views = {op.ptr: op for op in reversed(self.ops) if isinstance(op, MakeView)}

    def _axes(self, loop: For, accesses: Sequence[Access]) -> Iterator[tuple[set[int], list[range]]]:
        """How far a trip moves `accesses` of one tensor along an axis, and the numbers that each adds there.

        An axis is left out where they move with another value of a trip, or where values apart from `loop` differ."""
        counter, step = loop.body.args[0], self.constant(loop.step) or 1
        inside, places = {*region_values(loop.body)}, [self._starts(access) for access in accesses]
        widths = [each.extents if isinstance(each, TileLoad | TileStore) else None for each in accesses]
        for axis, cells in enumerate(zip(*places, strict=True)) if all(places) else ():
            others = {
                frozenset((each, count) for each, count in cell.items() if count and each not in (None, counter))
                for cell in cells
            }
            if len(others) == 1 and inside.isdisjoint(each for each, _ in others.pop()):
                taken = zip(cells, widths, strict=True)
                numbers = [range(cell[None], cell[None] + (width[axis] if width else 1)) for cell, width in taken]
                yield {cell[counter] * step for cell in cells}, numbers

    def _cells(self, access: Load | Store | Atomic) -> list[Sum]:
        """The place of an access along each axis of its tensor, none where its index spells no such places."""
        if (view := self.views.get(access.ptr)) is None:
            return []
        cells = [Counter[Value | None]() for _ in view.strides]
        for addend in self._operands(access.index, SUMS):
            made = self.made.get(addend)
            sides = [made.lhs, made.rhs] if isinstance(made, Binary) and made.op in PRODUCTS else []
            axis = next((axis for axis, stride in enumerate(view.strides) if stride in sides), None)
            if axis is not None:
                sides.remove(view.strides[axis])
                cells[axis].update(self._sum(sides[0]))
            elif addend != view.offset:
                return []
        return cells

    def _change(self, store: Store, loads: Iterable[Load]) -> tuple[Join, Value] | None:
        """How `store` joins what one of `loads` read of its element with a value, None where it does not.

        A test of what they read has to be the one that keeps an extreme, and only a sum may wrap as it is stored."""
        stored, place, guard = store.value, self._cells(store), self.guards.get(store.index)
        while isinstance(made := self.made.get(stored), Cast) and element(made.x.type).is_int:
            stored = made.x
        for held in [load.results[0] for load in loads if place and self._cells(load) == place]:
            ways = self._ways(made)
            if guard is not None and self.loads(guard.cond, loads):
                ways = self._compared(guard.cond, stored, held)
            ways = [way for way in ways if way[0].op is CombineOp.ADD or (way[0].atomic and stored == store.value)]
            if found := [(join, value) for join, mine, value in ways if self._stands_for(mine, held)]:
                return None if self.loads(found[0][1], loads) else found[0]
        return None

    def _compared(self, cond: Value, then: Value, other: Value) -> list[Way]:
        """The ways in which `then if cond else other` may keep an extreme.

        A comparison that a NaN fails keeps the total, so a float's total must be what stands where it fails."""
        made = self.made.get(cond)
        if not isinstance(made, Binary) or made.op not in GREATER:
            return []
        first, last, one, two = (self.same.get(each, each) for each in (made.lhs, made.rhs, then, other))
        if {first, last} != {one, two}:
            return []
        join = Join(CombineOp.MAX if GREATER[made.op] == (first == one) else CombineOp.MIN, compared=True)
        return [(join, other, then), *([] if element(then.type).is_float else [(join, then, other)])]

    def _feed_only(self, loop: For, loads: Sequence[Load], stores: Sequence[Store]) -> bool:
        """Whether nothing in `loop` takes what `loads` read but the values of `stores`, and their tests."""
        guards = [guard for store in stores if (guard := self.guards.get(store.index))]
        takers = (
            op.operands()[: -1 if op in stores else None]
            for op in walk(loop.body)
            if op not in guards and (op.terminator or isinstance(op, Atomic | For | If | Load | Store))
        )
        return not any(self.loads(value, loads) for taken in takers for value in taken)

    def _groups(self, loop: For) -> Iterator[list[Access]]:
        """The accesses of each tensor, apart where a number parts them on an axis that no trip moves on."""
        every = [op for op in walk(loop.body) if isinstance(op, Load | Store | Atomic | TileLoad | TileStore)]
        for tensor in dict.fromkeys(map(self._tensor, every)):
            accesses = [access for access in every if self._tensor(access) == tensor]
            axes = [numbers for paces, numbers in self._axes(loop, accesses) if paces == {0}]
            still = [numbers for numbers in axes if all(len(each) == 1 for each in numbers)]
            found: defaultdict[tuple[range, ...], list[Access]] = defaultdict(list)
            for access, *numbers in zip(accesses, *still, strict=True):
                found[tuple(numbers)].append(access)
            yield from found.values()

    def _is_apart(self, loop: For, accesses: Sequence[Access]) -> bool:
        """Whether each trip of `loop` reaches elements of one tensor that no other trip does.

        It does where, along one axis, every access moves with the loop alone, at one pace, and no two places meet."""
        return any(
            not more
            and all(len(each) <= abs(pace) for each in numbers)
            and len({each % pace for each in chain(*numbers)}) == len({*chain(*numbers)})
            for (pace, *more), numbers in self._axes(loop, accesses)
        )

    def _leaks(self, loop: For, place: int, links: Set[Value]) -> bool:
        """Whether anything but the total at `place` of what `loop` hands on is worked out from its `links`."""
        inside = [op for op in walk(loop.body) if not op.terminator]
        tests = {
            op.results: op.cond
            for op in inside
            if isinstance(op, Select | If) and not links.isdisjoint(op.results) and not holds_update(op)
        }
        kept = links | {*tests.values()}
        flows: list[tuple[tuple[Value, ...], tuple[Value, ...]]]
        flows = [((value,), ()) for at, value in enumerate(handed(loop.body)) if at != place]
        for op in inside:
            ends = [*map(handed, op.regions()), *([op.inits] if isinstance(op, For) else [])]
            flows += [((value,), (result,)) for end in ends for result, value in zip(op.results, end, strict=False)]
            flows.append((op.operands()[op.results in tests :], op.results))
        return any(kept.isdisjoint(made) and not kept.isdisjoint(taken) for taken, made in flows)

    def _may_update(self, kind: AtomicOp, dtype: Dtype) -> bool:
        """Whether threads may update an element of `dtype` in any order, each in one step."""
        if self.target is None or (dtype.is_float and kind is AtomicOp.ADD and not self.any_order):
            return False
        return plan(kind, str(dtype), self.target).strategy is not Strategy.REFUSED

    def _met(self, loop: For, accesses: Sequence[Access]) -> Changes:
        """What each store among `accesses` does to an element at which trips of `loop` may meet."""
        stores = [each for each in accesses if isinstance(each, Store)]
        loads = [each for each in accesses if isinstance(each, Load)]
        changed = {each.index: change for each in stores if (change := self._change(each, loads)) is not None}
        kinds = {join.atomic for join, _ in changed.values() if join.atomic}
        kinds |= {each.op for each in accesses if isinstance(each, Atomic)}
        alone, tensor = len(changed) == len(stores) == len(loads), self._tensor(accesses[0])
        alone = alone and not any(isinstance(each, TileLoad | TileStore) for each in accesses)
        if len(kinds) != 1 or kinds & LAST or not alone or not self._feed_only(loop, loads, stores):
            raise Kept(f"its trips may meet at an element of `{tensor.name}`, whose value their order decides")
        if stores and not self._may_update(kinds.pop(), element(tensor.type)):
            raise Kept(f"its trips meet at an element of `{tensor.name}`, which they must update in their order")
        return changed

    def _operands(self, value: Value, kinds: Container[Arith]) -> list[Value]:
        """The values that operations of `kinds` alone make `value` of."""
        made = self.made.get(value)
        if isinstance(made, Binary) and made.op in kinds:
            return [*self._operands(made.lhs, kinds), *self._operands(made.rhs, kinds)]
        return [value]

    def _parts(self, value: Value, held: Value, links: set[Value]) -> Sequence[tuple[Join | None, Value, Value]]:
        """What `value` is made of: how, the value that may lead to `held`, and one that must not."""
        match self.made.get(value):
            case For(inits=inits, body=body, results=results, start=start, stop=stop, step=step):
                place = results.index(value)
                links.add(inner := body.args[place + 1])
                total = self._total(handed(body)[place], inner, links)
                return [(total, inits[place], bound) for bound in (start, stop, step)]
            case Select(cond=cond, then=then, other=other):
                arms = then, other
            case If(cond=cond, then=then, orelse=orelse, results=results):
                arms = handed(then)[results.index(value)], handed(orelse)[results.index(value)]
            case made:
                return [way for way in self._ways(made) if self.reads(way[1], held)][:1]
        compared = [way for way in self._compared(cond, *arms) if self.reads(way[1], held)]
        return compared[:1] or [(None, arm, cond) for arm in arms]

    def _stands_for(self, value: Value, held: Value) -> bool:
        """Whether `value` is `held`, or the same number in a type that holds every one of `held`."""
        made, wide = self.made.get(value), element(value.type)
        kept = Arithmetic.LOSSLESS.common(element(held.type), wide) == wide
        return value == held or (isinstance(made, Cast) and made.x == held and kept)

    def _starts(self, access: Access) -> list[Sum]:
        """Where an access begins along each axis of its tensor, none where that is not known."""
        if not isinstance(access, TileLoad | TileStore):
            return self._cells(access)
        whole = access.view in self.views[self._tensor(access)].results
        return [*map(self._sum, access.starts)] if whole else []

    def _sum(self, value: Value) -> Sum:
        """How many times each other value is in `value`, their sum, and a number, which None counts.

        A type of fewer than 32 bits may wrap within the places of a tensor, so its sums are values of their own."""
        match self.made.get(value) if element(value.type).bits >= 32 else None:
            case Const(value=int(number)):
                return Counter({None: number})
            case Cast(x=inner) if element(inner.type).is_int and element(value.type).is_int:
                return self._sum(inner)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in ADDS:
                total = self._sum(lhs)
                total.update(_scaled(self._sum(rhs), ADDS[op]))
                return total
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in PRODUCTS:
                for times, part in ((self.constant(lhs), rhs), (self.constant(rhs), lhs)):
                    if times is not None:
                        return _scaled(self._sum(part), times)
        return Counter({self.same.get(value, value): 1})

    def _tensor(self, access: Access) -> Value:
        return self.tensors[access.view] if isinstance(access, TileLoad | TileStore) else access.ptr

    def _total(self, value: Value, held: Value, links: set[Value]) -> Join | None:
        """How `value` is made from `held` along `links`, which gains the values between.

        None where it is `held`."""
        if value == held:
            return None
        links.add(value)
        parts = self._parts(value, held, links)
        if not parts or any(self.reads(other, held) for _, _, other in parts):
            raise Kept(f"each of its trips reads the `{held.name}` that the trip before it made")
        joins = [join for own, before, _ in parts for join in (own, self._total(before, held, links)) if join]
        kinds = {replace(join, minus=False) for join in joins}
        if len(kinds) > 1:
            raise Kept(f"its trips join `{held.name}` in more than one way")
        return next(iter(kinds), None)

    def _totals(self, loop: For) -> Iterator[Join]:
        """How the trips of `loop` make each value that they hand on."""
        for place, (held, value) in enumerate(zip(loop.body.args[1:], handed(loop.body), strict=True)):
            links, dtype = {held}, element(held.type)
            total = self._total(value, held, links)
            if total is None or self._leaks(loop, place, links):
                raise Kept(f"each of its trips reads the `{held.name}` that the trip before it made")
            if dtype.part is not None or dtype.sub_byte:
                raise Kept(f"`{held.name}` is a {dtype}, whose totals threads do not join")
            if total.op in ROUNDED and dtype.is_float and not self.any_order:
                raise Kept("the contract of the kernel fixes the order of its sums")
            yield total

    def _ways(self, made: Op | None) -> list[Way]:
        """How an operation joins two values: the join, the value that it may hold already, and the other."""
        match made:
            case Binary(op=op, lhs=lhs, rhs=rhs) if ADDS.get(op) == -1:
                return [(Join(CombineOp.ADD, minus=True), lhs, rhs)]
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in JOINS:
                return [(Join(JOINS[op]), lhs, rhs), (Join(JOINS[op]), rhs, lhs)]
            case Math(fn=fn, args=(lhs, rhs)) if fn in EXTREMES:
                return [(Join(EXTREMES[fn]), lhs, rhs), (Join(EXTREMES[fn]), rhs, lhs)]
            case Select(cond=cond, then=then, other=other):
                return self._compared(cond, then, other)
        return []

    def changes(self, loop: For) -> Changes:
        """What each store of `loop` that other trips may meet does to its element, by the store's index.

        Raises `Kept` where the order of the trips decides what an element holds in the end."""
        found: Changes = {}
        for group in self._groups(loop):
            if not all(isinstance(each, Load | TileLoad) for each in group) and not self._is_apart(loop, group):
                found |= self._met(loop, group)
        return found

    def constant(self, value: Value) -> int | None:
        """The integer that a value is, None where only the launch or the device knows it."""
        made = self.made.get(value)
        return made.value if isinstance(made, Const) and isinstance(made.value, int) else None

    def divided(self, loop: For) -> tuple[Changes, tuple[Join, ...]]:
        """The `changes` of `loop` and the totals that it hands on, for threads that divide its trips.

        Raises `Kept` where they may not."""
        if not self.constant(loop.step):
            raise Kept("how far each of its trips goes is read at the launch")
        if any(isinstance(each.type, TileType) for op in walk(loop.body) for each in (*op.operands(), *op.results)):
            raise Kept("its trips work on whole rows")
        return self.changes(loop), tuple(self._totals(loop))

    def factors(self, value: Value) -> Counter[Value]:
        """The values whose product `value` is."""
        return Counter(self.same.get(each, each) for each in self._operands(value, PRODUCTS))

    def is_read(self, value: Value) -> bool:
        return any(value in op.operands() for op in self.ops)

    def loads(self, value: Value, ops: Iterable[Op]) -> bool:
        """Whether `value` is worked out from what one of `ops` reads from memory."""
        return self.reads(value, *(op.results[0] for op in ops if isinstance(op, Load)))

    def moves(self, op: Op, loop: For) -> bool:
        """Whether `op` takes or gives what a trip of `loop` counts or reads, which another may find changed."""
        found = [each.results[0] for each in walk(loop.body) if isinstance(each, Load)]
        return any(self.reads(value, loop.body.args[0], *found) for value in (*op.operands(), *op.results))

    def reads(self, value: Value, *held: Value) -> bool:
        """Whether `value` is worked out from one of `held`."""
        seen, pending = set[Value](), [value]
        while held and pending:
            if (found := pending.pop()) in held:
                return True
            if found not in seen:
                seen.add(found)
                pending += self.sources.get(found, ())
        return False

    def strides(self, loop: For, access: Load) -> bool:
        """Whether the trips of `loop` take elements that do not lie beside one another in memory."""
        counter, cells = loop.body.args[0], self._cells(access)
        return bool(cells) and not cells[-1][counter] and any(cell[counter] for cell in cells)
