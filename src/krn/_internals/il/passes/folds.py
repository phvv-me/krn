from collections.abc import Mapping
from dataclasses import replace

from ....compiler.contract import ReductionOrder
from ..context import Context, Pass
from ..ops import Binary, Broadcast, Cast, CombineOp, Fill, Math, Op, Select, TileReduce, Unary
from ..regions import Decision, Kernel, Region, uses
from ..types import TileType, Type
from ..values import Value

CHAINED = frozenset({CombineOp.ADD, CombineOp.MUL, CombineOp.MAX, CombineOp.MIN})
MAX_FOLD_RANK = 3


class FoldsPass(Pass):
    """Writes each reduction once.

    A count of lanes that were counted reads the first count, and a reduction of a reduction of the same kind is one
    fold over the axes of both."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        rewrite = _Rewrite(uses(kernel), order)
        body = rewrite.region(kernel.body)
        if not rewrite.decisions:
            return kernel
        return replace(kernel, body=body, decisions=(*kernel.decisions, *rewrite.decisions))


class _Rewrite:
    """One walk over the regions of a kernel, and the decisions that say which reductions became one."""

    def __init__(self, uses_of: dict[Value, list[Op]], order: ReductionOrder) -> None:
        self.uses = uses_of
        self.order = order
        self.decisions: list[Decision] = []

    def region(self, region: Region) -> Region:
        region = self._counted(region)
        if self.order is ReductionOrder.ROUTINE:
            region = self._chained(region)
        return Region(region.args, tuple(op.map_regions(self.region) for op in region.ops))

    def _counted(self, region: Region) -> Region:
        """The region with every count of lanes it already counted read from the first count of them."""
        defs = {result: operation for operation in region.ops for result in operation.results}
        counts = [
            operation
            for operation in region.ops
            if isinstance(operation, TileReduce) and operation.op is CombineOp.COUNT
        ]
        first: dict[tuple[Value, tuple[int, ...], bool, Type], Value] = {}
        firsts = {
            count.results[0]: first.setdefault(
                (_lanes_of(count.x, defs), count.axes, count.keepdims, count.results[0].type), count.results[0]
            )
            for count in counts
        }
        same = {later: earlier for later, earlier in firsts.items() if later != earlier}
        if not same:
            return region
        span = next(count.span for count in counts if count.results[0] in same)
        why = (
            f"{len(same)} more counts of the same lanes along one axis read the first: a map is valid where its tile is"
        )
        self.decisions.append(Decision("folds", "counted once", why, span))
        kept = (operation for operation in region.ops if not set(operation.results) & same.keys())
        return Region(region.args, tuple(operation.remap(lambda found: same.get(found, found)) for operation in kept))

    def _chained(self, region: Region) -> Region:
        """The region with a reduction of a reduction of one kind written as one fold over both axes."""
        made = {result: operation for operation in region.ops for result in operation.results}
        inners: set[Value] = set()
        for outer in region.ops:
            if isinstance(outer, TileReduce) and (inner := self._inner(outer, made)) is not None:
                fold = made[outer.results[0]] = self._joined(outer, inner)
                inners.add(inner.results[0])
                why = "a reduction of a reduction of the same kind folds in any order: one pass over the axes of both"
                self.decisions.append(Decision("folds", f"one fold over axes {list(fold.axes)}", why, outer.span))
        kept = (operation for operation in region.ops if not inners.intersection(operation.results))
        return Region(
            region.args,
            tuple(made[operation.results[0]] if operation.results else operation for operation in kept),
        )

    def _inner(self, outer: TileReduce, made: Mapping[Value, Op]) -> TileReduce | None:
        """The reduction `outer` reduces, when the two make one fold."""
        inner = made.get(outer.x)
        if outer.op not in CHAINED or not isinstance(inner, TileReduce) or inner.op is not outer.op:
            return None
        plain = not (inner.keepdims or outer.keepdims or inner.acc or outer.acc or inner.attrs or outer.attrs)
        alone = self.uses.get(inner.results[0], []) == [outer]
        tile = inner.x.type
        return inner if plain and alone and isinstance(tile, TileType) and len(tile.shape) <= MAX_FOLD_RANK else None

    @staticmethod
    def _joined(outer: TileReduce, inner: TileReduce) -> TileReduce:
        """`inner` then `outer` as one fold. The axes of `outer` count those that `inner` left."""
        tile = inner.x.type
        assert isinstance(tile, TileType)
        left = [axis for axis in range(len(tile.shape)) if axis not in inner.axes]
        return replace(outer, x=inner.x, axes=tuple(sorted((*inner.axes, *(left[axis] for axis in outer.axes)))))


def _lanes_of(value: Value, defs: Mapping[Value, Op]) -> Value:
    """The tile whose valid lanes `value` has."""
    made = defs.get(value)
    if not isinstance(made, Unary | Binary | Math | Cast | Select):
        return value
    tiles = {
        _lanes_of(operand, defs)
        for operand in made.operands()
        if isinstance(operand.type, TileType) and not _is_valid_everywhere(operand, defs)
    }
    return tiles.pop() if len(tiles) == 1 else value


def _is_valid_everywhere(value: Value, defs: Mapping[Value, Op]) -> bool:
    made = defs.get(value)
    return isinstance(made, Fill) or (isinstance(made, Broadcast) and not isinstance(made.x.type, TileType))
