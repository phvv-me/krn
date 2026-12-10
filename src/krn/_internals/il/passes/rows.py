"""A whole matrix held as one tile whose rows never meet, as a loop over its rows.

The chunks pass then puts the rows on the grid: `y[:, :] = x[:, :].cumprod(1)` scans each row apart, and one block
cannot stage the whole matrix."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from ..builder import Builder
from ..context import Context, Pass
from ..ops import (
    Binary,
    Cast,
    Const,
    Fill,
    Flip,
    Index,
    MakeView,
    Math,
    Op,
    Select,
    TileLoad,
    TileScan,
    TileStore,
    Unary,
    ViewDim,
)
from ..regions import Decision, Kernel, Region, max_id
from ..types import INDEX, Level, TileType, Type, element
from ..values import ConstValue, Ids, Value

MAPS = (Unary, Binary, Math, Select, Cast, Fill)
SCALARS = (Const, MakeView, ViewDim, Index, Unary, Binary, Math, Select, Cast)


class RowsPass(Pass):
    @staticmethod
    def _keeps_rows(op: Op, constants: Mapping[Value, ConstValue], shape: tuple[int, int]) -> bool:
        """Whether `op` keeps each row of the `shape` matrix to itself.

        A map, a load or store of the whole matrix, a flip or a scan along the columns, or a scalar op of no tile."""
        if isinstance(op, TileLoad | TileStore):
            return RowsPass._whole(op, constants, shape)
        if isinstance(op, Flip | TileScan):
            return op.axis == 1
        if isinstance(op, MAPS):
            return True
        tiled = any(isinstance(v.type, TileType) for v in op.operands())
        return isinstance(op, SCALARS) and not op.regions() and not tiled

    @staticmethod
    def _narrowed(type_: Type, width: int) -> Type:
        """A row's type for a type of the matrix: its tile cut to the row's `width`."""
        return TileType(type_.dtype, (width,), type_.layout) if isinstance(type_, TileType) else type_

    @staticmethod
    def _over_row(ops: Iterable[Op], builder: Builder, row: Value, width: int) -> None:
        """Each of `ops` emitted over row `row` of `width` elements.

        Loads and stores read and write that row, and flips and scans run along the row's only axis."""
        env: dict[Value, Value] = {}
        for op in ops:
            mapped = op.map_operands(lambda v: env.get(v, v))
            match mapped:
                case TileLoad() | TileStore():
                    mapped = replace(mapped, starts=(row, mapped.starts[1]), extents=(1, width), squeezed=(True, False))
                case Flip() | TileScan():
                    mapped = replace(mapped, axis=0)
            results = tuple(builder.value(RowsPass._narrowed(r.type, width), r.name) for r in op.results)
            env.update(zip(op.results, results, strict=True))
            builder.emit(replace(mapped, results=results))

    @staticmethod
    def _shape(kernel: Kernel, context: Context) -> tuple[int, int] | None:
        """The matrix every tile holds, when the kernel is one block whose ops all keep the rows apart.

        None where the kernel stays as it is: a matrix a block's shared memory holds is one block's work."""
        constants = {r: op.value for op in kernel.body.ops if isinstance(op, Const) for r in op.results}
        tiles = {r.type for op in kernel.body.ops for r in op.results if isinstance(r.type, TileType)}
        shapes = {t.shape for t in tiles}
        if any(constants.get(extent) != 1 for extent in kernel.launch.grid) or len(shapes) != 1:
            return None
        shape = shapes.pop()
        if (
            len(shape) != 2
            or shape[0] < 2
            or not all(RowsPass._keeps_rows(op, constants, shape) for op in kernel.body.ops)
        ):
            return None
        width = max(max(1, element(t).bits // 8) for t in tiles)
        return shape if shape[0] * shape[1] * width > context.target.shared_bytes else None

    @staticmethod
    def _split(ops: Iterable[Op]) -> tuple[list[Op], list[Op]]:
        """The scalar ops, which stay before the loop, and the tile ops and stores, which run once a row."""
        outside: list[Op] = []
        inside: list[Op] = []
        for op in ops:
            tiled = isinstance(op, TileStore) or any(isinstance(r.type, TileType) for r in op.results)
            (inside if tiled else outside).append(op)
        return outside, inside

    @staticmethod
    def _unflipped(ops: Sequence[Op]) -> list[Op]:
        """`ops` with each flip, scan and flip along one axis as the scan the other way.

        The flips must have no other reader: the scan of the reversed row reversed back is the row's reverse scan."""
        readers = Counter(v for op in ops for v in op.operands())
        made = {r: op for op in ops for r in op.results}
        dropped: set[int] = set()
        out: list[Op] = []
        for op in ops:
            inner = made.get(op.x) if isinstance(op, Flip) else None
            first = made.get(inner.x) if isinstance(inner, TileScan) else None
            if (
                isinstance(op, Flip)
                and isinstance(inner, TileScan)
                and isinstance(first, Flip)
                and op.axis == inner.axis == first.axis
                and readers[inner.results[0]] == readers[first.results[0]] == 1
            ):
                dropped |= {id(inner), id(first)}
                out.append(replace(inner, x=first.x, reverse=not inner.reverse, results=op.results))
            else:
                out.append(op)
        return [op for op in out if id(op) not in dropped]

    @staticmethod
    def _whole(op: TileLoad | TileStore, constants: Mapping[Value, ConstValue], shape: tuple[int, int]) -> bool:
        """Whether `op` loads or stores the whole matrix from its first element."""
        return (
            op.extents == shape
            and not any(op.squeezed)
            and all(bound is None for bound in op.bounds)
            and all(constants.get(start) == 0 for start in op.starts)
        )

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        """The kernel as a loop over its rows, where no block holds the matrix and no op joins two rows.

        Each row is then a tile of its own, scanned along its only axis, and a flip on both sides of a scan is the
        scan the other way."""
        if (shape := self._shape(kernel, context)) is None:
            return kernel
        outside, inside = self._split(kernel.body.ops)
        builder = Builder(Ids(max_id(kernel) + 1))
        with builder.region() as made:
            zero = builder.const(0, INDEX)
            with builder.for_(Level.GRID, zero, builder.const(shape[0], INDEX), name="row") as loop:
                self._over_row(self._unflipped(inside), builder, loop.index, shape[1])
                loop.yield_()
        why = f"each of its {shape[0]} rows of {shape[1]} elements is scanned or mapped apart from the others"
        decision = Decision("rows", "a loop over the rows", why, inside[0].span)
        body = Region(kernel.body.args, (*outside, *made.ops))
        return replace(kernel, body=body, decisions=(*kernel.decisions, decision))
