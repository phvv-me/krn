"""The tiles that the lanes of a block hold in whole rows, because a reduction folds the rows."""

from collections.abc import Iterable
from math import prod

from .. import ops
from ..ops import Op
from ..regions import Kernel, Region
from ..types import PtrType, Space, TileLayout, TileType
from ..values import Value
from .constants import ELEMENTWISE

LOOPS = (ops.For, ops.While)


class OwnedRows:
    """The sets of tiles that share their rows, each joined by the operations that keep a row to itself.

    A cyclic tile spreads each row over the lanes, so folding its rows combines the lanes once a row. Where the rows
    divide evenly over the lanes, a lane that holds whole rows folds them alone, and reads what was folded of a row
    beside the row. A set takes that layout when a reduction folds its rows, nothing reads it across them, and no tensor
    of device memory is loaded or stored through it as deep in the loops as the reduction: lanes that run along a row
    read device memory together, and lanes that hold a row each do not."""

    def __init__(self, kernel: Kernel, threads: int, local: set[int]) -> None:
        self.threads = threads
        self.local = local
        self.parent: dict[int, int] = {}
        self.shapes: dict[int, tuple[int, ...]] = {}
        self.barred: set[int] = set()
        self.folded: dict[int, int] = {}
        self.moved: dict[int, int] = {}
        self.views: dict[int, Space] = {}
        self.depth = 0
        self._scan(kernel.body)

    def _bar(self, values: Iterable[Value]) -> None:
        self.barred.update(self._tiles(values))

    def _join(self, values: Iterable[Value]) -> None:
        roots = [self._root(tile) for tile in self._tiles(values)]
        self.parent.update((root, roots[0]) for root in roots)

    def _root(self, tile: int) -> int:
        while (above := self.parent.setdefault(tile, tile)) != tile:
            tile = above
        return tile

    def _scan(self, region: Region) -> None:
        for op in region.ops:
            getattr(self, f"visit_{type(op).__name__}", self._visit)(op)
            self.depth += isinstance(op, LOOPS)
            for inner in op.regions():
                self._scan(inner)
            self.depth -= isinstance(op, LOOPS)

    def _takes_rows(self, members: list[int]) -> bool:
        """Whether the lanes hold the tiles `members` in whole rows."""
        folds = [self.folded[tile] for tile in members if tile in self.folded]
        moves = [self.moved[tile] for tile in members if tile in self.moved]
        return (
            bool(folds)
            and self.barred.isdisjoint(members)
            and self.local.isdisjoint(members)
            and prod(self.shapes[members[0]][:-1]) % self.threads == 0
            and all(depth < min(folds) for depth in moves)
        )

    def _tiles(self, values: Iterable[Value]) -> dict[int, tuple[int, ...]]:
        """The shape of each tile among `values`, recorded as it is first met."""
        tiles = {value.id: value.type for value in values if isinstance(value.type, TileType)}
        self.barred.update(tile for tile, kind in tiles.items() if kind.layout is not TileLayout.CYCLIC)
        shapes = {tile: kind.shape for tile, kind in tiles.items()}
        self.shapes.update(shapes)
        return shapes

    def _transfer(self, view: Value, value: Value) -> None:
        """A load or a store of a tile, which device memory answers best along its rows."""
        if self._tiles((value,))[value.id][-1] > 1 and self.views.get(view.id) is not Space.SHARED:
            self.moved[value.id] = max(self.depth, self.moved.get(value.id, self.depth))

    def _visit(self, op: Op) -> None:
        """An operation on each element joins the rows of tiles of one shape, and any other reads across rows."""
        values = (*op.results, *op.operands())
        if not isinstance(op, (*ELEMENTWISE, ops.TileRaise)):
            self._bar(op.operands())
            self._tiles(op.results)
        elif len(set(self._tiles(values).values())) == 1:
            self._join(values)
        else:
            self._bar(values)

    def values(self) -> frozenset[int]:
        """The ids of every tile held in whole rows."""
        if self.threads == 1:
            return frozenset()
        sets: dict[int, list[int]] = {}
        for tile in self.shapes:
            sets.setdefault(self._root(tile), []).append(tile)
        return frozenset(tile for members in sets.values() if self._takes_rows(members) for tile in members)

    def visit_Broadcast(self, op: ops.Broadcast) -> None:
        """A row's one value read along the row stays with the row. Any other broadcast reads across rows."""
        narrow, wide = self._tiles((op.x, op.results[0])).values()
        if narrow == (*wide[:-1], 1):
            self._join((op.x, op.results[0]))
        else:
            self._bar((op.x,))

    def visit_For(self, op: ops.For) -> None:
        end = op.body.ops[-1] if op.body.ops else None
        if isinstance(end, ops.Yield):
            for carried in zip(op.inits, op.body.args[1:], end.values, op.results, strict=True):
                self._join(carried)

    def visit_If(self, op: ops.If) -> None:
        """The tiles that the branches choose between are held as they were."""
        self._bar(op.results)
        for branch in op.regions():
            self._bar(branch.ops[-1].operands() if branch.ops else ())

    def visit_MakeView(self, op: ops.MakeView) -> None:
        if isinstance(op.ptr.type, PtrType):
            self.views[op.results[0].id] = op.ptr.type.space

    def visit_Pad(self, op: ops.Pad) -> None:
        """Padding by nothing keeps every element where it was."""
        if any((*op.before, *op.after)):
            self._bar(op.operands())
            self._tiles(op.results)
        else:
            self._join((op.x, op.results[0]))

    def visit_TileLoad(self, op: ops.TileLoad) -> None:
        self._transfer(op.view, op.results[0])

    def visit_TileReduce(self, op: ops.TileReduce) -> None:
        shape = self._tiles((op.x,))[op.x.id]
        if op.keepdims and op.axes == (len(shape) - 1,) and op.acc is None and shape[-1] > 1:
            self._join((op.x, op.results[0]))
            self.folded[op.x.id] = min(self.depth, self.folded.get(op.x.id, self.depth))
        else:
            self._bar(op.operands())
            self._tiles(op.results)

    def visit_TileStore(self, op: ops.TileStore) -> None:
        self._transfer(op.view, op.value)

    def visit_While(self, op: ops.While) -> None:
        self._bar((*op.operands(), *op.results))
        for region in op.regions():
            self._bar((*region.args, *(region.ops[-1].operands() if region.ops else ())))

    def visit_Yield(self, op: ops.Yield) -> None:
        """The operation that holds the region says how the values it yields are held."""
