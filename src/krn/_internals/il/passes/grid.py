"""A grid longer than the target launches along y or z, launched as one row of blocks along x.

A tile is logical: `rows, cols = block.tile(1, 64)` over a million rows asks for a million blocks along y, and an
NVIDIA GPU takes at most 65535 there but 2**31 - 1 along x. The launch then has as many blocks along x as the logical
grid has in all, and each block reads its logical coordinates from its rank (x fastest, then y, then z), so every
logical block runs once, in the order the hardware would have run the logical grid."""

from collections.abc import Mapping
from dataclasses import replace
from math import prod

from ....frontend.geometry import Blocks
from ...constants import GRID_FOLDED
from ..builder import Builder, Rewriter
from ..context import Context, Pass
from ..host import launch_extents
from ..ops import Axis, Index, IndexKind
from ..regions import Decision, Kernel, Launch, Workspace, max_id, walk
from ..types import INDEX
from ..values import Ids, Value

READS = (IndexKind.BLOCK_ID, IndexKind.GRID_DIM)


class GridPass(Pass):
    """Folds the grid onto x where the target cannot launch it as the kernel tiles it. `scalars` are the launch's entry
    scalars and tensor extents by ABI name, which the grid is evaluated from; without them the grid stays."""

    def __init__(self, scalars: Mapping[str, int | float] | None) -> None:
        self.scalars = scalars

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        limits = context.target.grid_limits
        clustered = isinstance(context.geometry, Blocks) and context.geometry.cluster is not None
        if limits is None or self.scalars is None or clustered:
            return kernel
        try:
            grid = (*launch_extents(kernel, self.scalars)[0], 1, 1)[:3]
        except ValueError:
            return kernel
        fits = all(blocks <= limit for blocks, limit in zip(grid, limits, strict=True))
        reads = any(
            isinstance(op, Index) and op.kind in READS for function in kernel.functions for op in walk(function.body)
        )
        if fits or prod(grid) > limits[0] or reads:
            return kernel
        folded = _Folder().run(kernel)
        why = (
            f"the logical grid {' x '.join(map(str, grid))} exceeds the {limits[1]} blocks {context.target.arch} "
            f"launches along y and z, so the launch is {prod(grid)} blocks along x and each block reads its "
            "coordinates from its rank"
        )
        return replace(folded, decisions=(*folded.decisions, Decision("grid", GRID_FOLDED, why)))


class _Folder(Rewriter):
    """The rewrite: each read of a block's coordinate or of the grid's extent becomes the logical one, and the launch
    the logical grid's blocks along x, defined once the logical extents are."""

    def _blocks(self) -> Value:
        x, y, z = map(self._extent, Axis)
        return self.builder.mul(self.builder.mul(x, y), z, name="grid_folded")

    def _coordinate(self, axis: Axis) -> Value:
        """A block's logical coordinate along `axis`, from its rank along x: x fastest, then y, then z."""
        builder = self.builder
        rank, width = builder.index(IndexKind.BLOCK_ID, Axis.X), self._extent(Axis.X)
        match axis:
            case Axis.X:
                return builder.mod(rank, width)
            case Axis.Y:
                return builder.mod(builder.div(rank, width), self._extent(Axis.Y))
            case Axis.Z:
                return builder.div(rank, builder.mul(width, self._extent(Axis.Y)))

    def _extent(self, axis: Axis) -> Value:
        """The logical grid's extent along `axis`, as an index."""
        value = self.lookup(self.logical[list(Axis).index(axis)])
        return value if value.type == INDEX else self.builder.cast(value, INDEX)

    def run(self, kernel: Kernel) -> Kernel:
        self.kernel, self.env = kernel, {}
        self.builder = builder = Builder(Ids(max_id(kernel) + 1))
        grid = kernel.launch.grid
        with builder.region(kernel.body.args) as scope:
            self.logical = (*grid, *(builder.const(1, INDEX) for _ in range(3 - len(grid))))
            pending = set(grid) & {result for op in kernel.body.ops for result in op.results}
            physical = None if pending else self._blocks()
            for op in kernel.body.ops:
                self.visit(op)
                pending.difference_update(op.results)
                if physical is None and not pending:
                    physical = self._blocks()
        if physical is None:
            raise ValueError(f"{kernel.name}: the launch grid is not defined at the top level of the body")
        return replace(
            kernel,
            body=scope.region,
            launch=Launch((physical,), tuple(map(self.lookup, kernel.launch.block))),
            workspaces=tuple(Workspace(w.ptr, self.lookup(w.count)) for w in kernel.workspaces),
        )

    def visit_Index(self, op: Index) -> None:
        if op.kind not in READS:
            self.copy(op)
            return
        builder = self.builder
        with builder.at(op.span):
            value = self._extent(op.axis) if op.kind is IndexKind.GRID_DIM else self._coordinate(op.axis)
            result = op.results[0]
            self.bind(result, value if value.type == result.type else builder.cast(value, result.type))
