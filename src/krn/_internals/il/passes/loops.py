"""A plain loop of a row as the operation on the whole row that it spells.

`for j in range(n): out[i, j] = a[i, j] - mean` becomes a load, a subtraction and a store of the row, which the chunk
and tile passes share out over the threads of a block or of many. Left as a loop, every thread of the row's block runs
all of it: a row of 1,000,000 elements took 58 ms on an M4 Pro, and 29 us as one operation (2026-12-24)."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace

from ....compiler.ir import LANEWISE
from ....compiler.ir import Op as Arith
from ..builder import Builder
from ..ops import Binary, Cast, Const, For, Intrinsic, Load, MakeView, Math, Op, Select, Store, Unary
from ..regions import Decision, Kernel, walk
from ..types import Level, TileType, element
from ..values import Ids, Value
from .exceptions import Kept

ADDS = (Arith.ADD, Arith.WADD)
PRODUCTS = (Arith.MUL, Arith.WMUL)

type _Window = tuple[tuple[Value | None, int | None], ...]


def _is_elementwise(op: Op) -> bool:
    """Whether `op` computes each element from the same element of its operands."""
    lanewise = isinstance(op, Intrinsic) and op.name.startswith(LANEWISE)
    return lanewise or isinstance(op, Unary | Binary | Math | Select | Cast | Const)


def lifted(kernel: Kernel, row: Sequence[Op], ids: Ids) -> tuple[list[Op], list[Decision]]:
    """The operations of a row, with each loop of independent passes as operations on tiles.

    `row` stands in a loop over rows of `kernel`. The decisions name what became of each loop."""
    made = {result: op for op in walk(kernel.body) for result in op.results}
    views = {op.ptr: op for op in kernel.body.ops if isinstance(op, MakeView)}
    ops: list[Op] = []
    decisions: list[Decision] = []
    for op in row:
        if not isinstance(op, For) or op.level is not Level.SERIAL:
            ops.append(op)
            continue
        builder = Builder(ids)
        try:
            passes = _Nest(op, made, views, builder).lift()
        except Kept as kept:
            ops.append(op)
            decisions.append(Decision("chunks", "a loop in every thread of its row", str(kept), op.span))
        else:
            ops += builder.current
            why = f"its {passes} passes take elements of their own"
            decisions.append(Decision("chunks", "a loop as one operation on its row", why, op.span))
    return ops, decisions


class _Nest:
    """A loop, or loops held in one another, whose passes each load and store elements of their own.

    A window is what the passes take of a tensor: at each axis a place, None for 0, and the counter that runs along
    the axis from there, None where the place is all they take."""

    def __init__(self, loop: For, made: Mapping[Value, Op], views: Mapping[Value, MakeView], builder: Builder) -> None:
        self.made, self.views, self.builder, self.zero = made, views, builder, loop.start
        self.counters, self.shape, self.ops = self._opened(loop)
        self.inside = {result for op in self.ops for result in op.results}
        self.env: dict[Value, Value] = {}
        self.loaded: defaultdict[Value, set[_Window]] = defaultdict(set)
        self.stored: dict[Value, _Window] = {}

    def _constant(self, value: Value) -> int | None:
        made = self.made.get(value)
        found = made.value if isinstance(made, Const) else None
        return found if isinstance(found, int) and not isinstance(found, bool) else None

    def _emit(self, op: Op) -> None:
        match op:
            case Store():
                self._store(op)
            case Load():
                self._load(op)
            case _:
                self._map(op)

    def _factor(self, term: Value, stride: Value) -> Value | None:
        """The index that `term` multiplies by `stride`, None for another term."""
        made = self.made.get(term)
        if isinstance(made, Binary) and made.op in PRODUCTS and stride in (made.lhs, made.rhs):
            return made.lhs if made.rhs == stride else made.rhs
        return None

    def _load(self, op: Load) -> None:
        window = self._window(op.ptr, op.index)
        if op.ptr in self.stored:
            raise Kept(f"it reads `{op.ptr.name}` after it stores into it")
        self.loaded[op.ptr].add(window)
        starts, extents, squeezed = self._spanned(window)
        self.env[op.results[0]] = (
            self.builder.load(op.ptr, self._outside(op.index))
            if all(squeezed)
            else self.builder.tile_load(self.views[op.ptr].results[0], starts, extents, squeezed)
        )

    def _map(self, op: Op) -> None:
        """Emits `op` over tiles, where a number stands for a tile of itself."""
        given = [self._value(operand) for operand in op.operands()]
        tiled = any(isinstance(value.type, TileType) for value in given)
        if tiled and not isinstance(op, Binary):
            given = [v if isinstance(v.type, TileType) else self.builder.fill(v, self.shape) for v in given]
        over = dict(zip(op.operands(), given, strict=True))
        kinds = [TileType(element(r.type), tuple(self.shape)) if tiled else r.type for r in op.results]
        results = tuple(self.builder.value(kind, r.name) for kind, r in zip(kinds, op.results, strict=True))
        self.builder.emit(replace(op.map_operands(over.__getitem__), results=results))
        self.env.update(zip(op.results, results, strict=True))

    def _needed(self) -> set[Value]:
        """The values that reach a store as what it stores, and not only as an index."""
        needed: set[Value] = set()
        pending = [op.value for op in self.ops if isinstance(op, Store)]
        while pending:
            value = pending.pop()
            if value not in needed:
                needed.add(value)
                made = self.made.get(value) if value in self.inside else None
                pending += () if made is None or isinstance(made, Load) else made.operands()
        return needed

    def _opened(self, loop: For) -> tuple[list[Value], list[int], list[Op]]:
        """The counters, the lengths and the operations of `loop` and of the loops that end its passes."""
        extent = self._constant(loop.stop)
        if loop.inits:
            raise Kept("each of its passes starts from the one before")
        if self._constant(loop.start) != 0 or self._constant(loop.step) != 1 or extent is None or extent < 1:
            raise Kept("it does not run from 0 to a length known when the kernel is captured")
        body = [op for op in loop.body.ops if not op.terminator]
        held = body[-1] if body else None
        if not isinstance(held, For) or held.level is not Level.SERIAL:
            return [loop.body.args[0]], [extent], body
        counters, shape, ops = self._opened(held)
        return [loop.body.args[0], *counters], [extent, *shape], [*body[:-1], *ops]

    def _outside(self, value: Value) -> Value:
        """`value`, which no counter reaches, computed before the loop."""
        if value in self.counters:
            raise Kept("one of its indexes is more than a counter past a place")
        if value in self.env or value not in self.inside:
            return self.env.get(value, value)
        made = self.made[value]
        if not _is_elementwise(made):
            raise Kept("one of its indexes is read from memory")
        for operand in made.operands():
            self._outside(operand)
        self._map(made)
        return self.env[value]

    def _place(self, index: Value) -> tuple[Value | None, int | None]:
        """An axis's index as a place, a counter, or a counter past a place."""
        made = self.made.get(index)
        counted = made.x if isinstance(made, Cast) else index
        if counted in self.counters:
            return None, self.counters.index(counted)
        if isinstance(made, Binary) and made.op in ADDS and index in self.inside:
            for counter, place in ((made.lhs, made.rhs), (made.rhs, made.lhs)):
                if counter in self.counters:
                    return place, self.counters.index(counter)
        return index, None

    def _spanned(self, window: _Window) -> tuple[list[Value], list[int], list[bool]]:
        """The window's starts, its extents and which axes it drops, as a tile's load and store take them."""
        starts = [self.zero if place is None else self._outside(place) for place, _ in window]
        extents = [1 if counter is None else self.shape[counter] for _, counter in window]
        return starts, extents, [counter is None for _, counter in window]

    def _store(self, op: Store) -> None:
        window = self._window(op.ptr, op.index)
        if all(counter is None for _, counter in window):
            raise Kept(f"its passes store one element of `{op.ptr.name}` after another")
        if self.stored.setdefault(op.ptr, window) != window or self.loaded[op.ptr] - {window}:
            raise Kept(f"a pass takes `{op.ptr.name}` at more than one place")
        value = self._value(op.value)
        tile = value if isinstance(value.type, TileType) else self.builder.fill(value, self.shape)
        starts, extents, squeezed = self._spanned(window)
        self.builder.tile_store(self.views[op.ptr].results[0], starts, extents, tile, squeezed)

    def _terms(self, index: Value) -> list[Value]:
        """The terms whose sum is an element's offset."""
        made = self.made.get(index)
        if isinstance(made, Binary) and made.op in ADDS:
            return [*self._terms(made.lhs), *self._terms(made.rhs)]
        return [index]

    def _value(self, value: Value) -> Value:
        """What stands for `value`: a counter is the tile that counts along its axis."""
        if value in self.counters and value not in self.env:
            axis = self.counters.index(value)
            self.env[value] = self.builder.arange(axis, self.shape, dtype=element(value.type))
        return self.env.get(value, value)

    def _window(self, tensor: Value, index: Value) -> _Window:
        """What the passes take of `tensor` at the offset `index`, along all of the nest's axes or none."""
        view, terms = self.views.get(tensor), self._terms(index)
        if view is None or view.offset not in terms:
            raise Kept(f"`{tensor.name}` is not taken as a tensor argument")
        terms.remove(view.offset)
        found: list[tuple[Value | None, int | None]] = []
        for stride in view.strides:
            term = next((term for term in terms if self._factor(term, stride) is not None), None)
            factor = None if term is None else self._factor(term, stride)
            found.append((None, None) if factor is None else self._place(factor))
            terms = [other for other in terms if other != term]
        axes = [counter for _, counter in found if counter is not None]
        if terms or axes not in ([], [*range(len(self.shape))]):
            raise Kept(f"its passes take no window of `{tensor.name}`")
        return tuple(found)

    def lift(self) -> str:
        """Emits the nest as operations on tiles of its shape, which it returns as text."""
        needed = self._needed()
        for op in self.ops:
            if not (isinstance(op, Load | Store) or _is_elementwise(op)):
                raise Kept(f"its body holds a {op.head}")
            if isinstance(op, Store) or not needed.isdisjoint(op.results):
                with self.builder.at(op.span):
                    self._emit(op)
        return " x ".join(map(str, self.shape))
