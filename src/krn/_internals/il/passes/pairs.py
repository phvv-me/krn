"""The pairs pass: two dependent reductions of one row become one pass over it, with a combine that is known.

A normalize row reduces twice, the second about the first's result: a center (the maximum, or the mean), then the sum of
something about the center (`exp(x - max)`, or `(x - mean)**2`), and only then writes. Planned as written, a long row is
read three times, where the hand library reads it once. The two have a combine that folds a row piece by piece, so the
pass replaces the pair by one `TileOnline` operation whose lowering folds each lane's elements in one pass:

- `SOFTMAX`: (peak, total) with total the sum of exp(x - peak). Two pieces join as
  (m, s) + (m', s') = (M, s * exp(m - M) + s' * exp(m' - M)) with M the larger peak (the online maximum of Milakov and
  Gimelshein).
- `MOMENTS`: (mean, m2) with m2 the sum of (x - mean)**2. Two pieces of counts n and n' join as Chan's update, with
  delta = mean' - mean, n + n' elements, mean + delta * n' / (n + n'), and m2 + m2' + delta**2 * n * n' / (n + n')
  (Welford's pass is the case of one element a piece).

The pieces are a lane's elements inside a block (`softmax_block`, `moments_block` join the lanes) and the chunks of a
long row across blocks (the chunks pass carries the pair through its workspaces). The fold's order is the plan's: a
declared reduction may be evaluated in any order (decision 2), so a pinned or canonical order of the contract keeps the
two passes, and the decision says so. Every count of the same lanes in a region is folded once.

The pass matches only the precise `exp` and a mean over the row's extent: on apple_m4 (2026-11-26) the one-pass
lowering ran 10% to 30% slower than the separate folds at every row a block holds (softmax 512 x 393,216, layer norm
112 x 2,097,152 and 4096 x 4096), so the family kernels' `fast.exp` and counted `mean` stay separate folds until it
is as cheap as they are.
"""

from collections.abc import Mapping
from dataclasses import replace

from krn._internals.dataclass import node
from krn.compiler.contract import ReductionOrder
from krn.compiler.ir import Fn
from krn.compiler.ir import Op as Arith

from ..builder import Builder
from ..context import Context, Pass
from ..ops import (
    Binary,
    Broadcast,
    Cast,
    CollectiveScope,
    CombineOp,
    Const,
    Fill,
    FoldKind,
    Math,
    OnlineKind,
    Op,
    Select,
    TileFold,
    TileOnline,
    TileReduce,
    Unary,
)
from ..regions import Decision, Kernel, Region, uses
from ..types import TileType, Type
from ..values import Value

CHAINED = frozenset({CombineOp.ADD, CombineOp.MUL, CombineOp.MAX, CombineOp.MIN})  # the kinds a chain folds as one
MAX_FOLD_RANK = 3  # the rank a `TileFold` takes


def softmax_block(b: Builder, peak: Value, total: Value, scope: CollectiveScope) -> tuple[Value, Value]:
    """The lanes' (peak, total) pairs joined over `scope` (the block, or one group for a row a group holds): the
    largest peak, then every total rescaled to it."""
    top = b.reduce(CombineOp.MAX, peak, scope)
    scaled = b.mul(total, b.math(Fn.EXP, b.sub(peak, top)))
    return top, b.reduce(CombineOp.ADD, scaled, scope)


def moments_block(
    b: Builder, count: Value, mean: Value, m2: Value, scope: CollectiveScope = CollectiveScope.BLOCK
) -> tuple[Value, Value]:
    """The lanes' (count, mean, m2) joined over `scope`: the mean of the means weighted by their counts, then each m2
    carried to it (Chan's update over many pieces at once)."""
    total = b.reduce(CombineOp.ADD, count, scope)
    center = b.div(b.reduce(CombineOp.ADD, b.mul(count, mean), scope), total)
    spread = b.sub(mean, center)
    return center, b.reduce(CombineOp.ADD, b.add(m2, b.mul(count, b.mul(spread, spread))), scope)


class PairPass(Pass):
    """Replaces each pair of dependent reductions that has a known combine by a `TileOnline`. A pair is two reductions
    of one region: the top level of the body, or the body of a rows loop or a branch, where a row's reductions stand
    inside its loop. A pair split across two regions is left as it is."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        rewrite = _Rewrite(uses(kernel), order)
        body = rewrite.region(kernel.body)
        if not rewrite.decisions:
            return kernel
        return replace(kernel, body=body, decisions=(*kernel.decisions, *rewrite.decisions))


class _Rewrite:
    """One walk over the regions of a kernel: each region's pairs are replaced (under a routine order), and the
    decisions say what was done or kept."""

    def __init__(self, uses_of: dict[Value, list[Op]], order: ReductionOrder) -> None:
        self.uses = uses_of
        self.order = order
        self.decisions: list[Decision] = []

    def region(self, region: Region) -> Region:
        region = self._chained(self._counted(region))
        found = _Matcher(region, self.uses).pairs()
        if self.order is not ReductionOrder.ROUTINE:
            self.decisions.extend(self._kept(pair) for pair in found)
            found = []
        self.decisions.extend(self._made(pair) for pair in found)
        online: dict[Op, _Pair] = {pair.first: pair for pair in found}
        gone: set[Op] = {pair.second for pair in found} | {drop for pair in found for drop in pair.drops}
        ops: list[Op] = []
        for op in region.ops:
            if (pair := online.get(op)) is not None:
                ops.extend((op, pair.online()) if pair.keeps else (pair.online(),))
            elif op not in gone:
                ops.append(op.map_regions(self.region))
        return Region(region.args, tuple(ops))

    def _counted(self, region: Region) -> Region:
        """The region with every count of lanes it already counted read from the first count of them.

        A `mean`'s check, its divisor and a variance's count are then one fold of the row."""
        defs = {result: operation for operation in region.ops for result in operation.results}
        counts = [
            operation
            for operation in region.ops
            if isinstance(operation, TileReduce) and operation.op is CombineOp.COUNT
        ]
        first: dict[tuple[Value, int, bool, Type], Value] = {}
        firsts = {
            count.results[0]: first.setdefault(
                (_lanes_of(count.x, defs), count.axis, count.keepdims, count.results[0].type), count.results[0]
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
        self.decisions.append(Decision("pairs", "counted once", why, span))
        kept = (operation for operation in region.ops if not set(operation.results) & same.keys())
        return Region(region.args, tuple(operation.remap(lambda found: same.get(found, found)) for operation in kept))

    def _chained(self, region: Region) -> Region:
        """The region with each reduction of a reduction of the same kind written as one fold over both axes.

        A declared reduction folds in any order (decision 2), so the union of the axes is one pass over the operand
        that holds no tile of partial results between the two (`mean_of`'s `.sum(axis=1).sum()`); a contract that pins
        the order keeps the two."""
        defs = {result: operation for operation in region.ops for result in operation.results}
        joined = {
            outer: inner
            for outer in region.ops
            if isinstance(outer, TileReduce) and (inner := self._inner(outer, defs)) is not None
        }
        joined = {outer: inner for outer, inner in joined.items() if inner not in joined}  # two at a time
        if not joined or self.order is not ReductionOrder.ROUTINE:
            return region
        inners = set(joined.values())
        folds: dict[Op, TileFold] = {outer: self._folded(outer, inner) for outer, inner in joined.items()}
        for outer, fold in folds.items():
            why = "a reduction of a reduction of the same kind folds in any order: one pass over the union of the axes"
            self.decisions.append(Decision("pairs", f"one fold over axes {list(fold.axes)}", why, outer.span))
        kept = (operation for operation in region.ops if operation not in inners)
        return Region(region.args, tuple(folds.get(operation, operation) for operation in kept))

    def _inner(self, outer: TileReduce, defs: Mapping[Value, Op]) -> TileReduce | None:
        """The reduction `outer` reduces, when the two make one fold.

        They do when they are the same kind (a sum, a product, a maximum or a minimum), neither keeps its axis nor
        carries an accumulator or a note, and `outer` is the only reader."""
        if outer.op not in CHAINED:
            return None
        inner = defs.get(outer.x)
        if not isinstance(inner, TileReduce) or inner.op is not outer.op:
            return None
        plain = not (inner.keepdims or outer.keepdims or inner.acc or outer.acc or inner.attrs or outer.attrs)
        alone = self.uses.get(inner.results[0], []) == [outer]
        tile = inner.x.type
        return inner if plain and alone and isinstance(tile, TileType) and len(tile.shape) <= MAX_FOLD_RANK else None

    @staticmethod
    def _folded(outer: TileReduce, inner: TileReduce) -> TileFold:
        """The one fold of `inner` then `outer`.

        `outer`'s axis is counted in `inner`'s operand, where the axis `inner` removed shifts the later ones by one."""
        moved = outer.axis + (outer.axis >= inner.axis)
        kind = FoldKind(outer.op.value)
        return TileFold((kind,), (inner.x,), tuple(sorted((inner.axis, moved))), results=outer.results, span=outer.span)

    def _kept(self, pair: _Pair) -> Decision:
        return Decision(
            "pairs",
            f"kept two passes: {pair.kind}",
            f"the {self.order} order of the contract fixes how each reduction folds, and one pass reorders them",
            pair.second.span,
        )

    @staticmethod
    def _made(pair: _Pair) -> Decision:
        return Decision(
            "pairs",
            f"one pass for {pair.kind}",
            "the second reduction is taken about the first's result, and the pair folds in one pass with a known "
            "combine (decision 2: a declared reduction's order is the plan's)",
            pair.second.span,
        )


@node
class _Pair:
    """One pair found: the first reduction (where the online op goes, and which stays when `keeps`), the second (gone),
    the ops that only fed the pair (gone), and the value that stands for the pair's center."""

    kind: OnlineKind
    first: TileReduce
    second: TileReduce
    center: Value
    drops: tuple[Op, ...]
    keeps: bool

    def online(self) -> TileOnline:
        return TileOnline(
            self.kind,
            self.first.x,
            self.first.axis,
            results=(self.center, self.second.results[0]),
            span=self.first.span,
        )


class _Matcher:
    """Finds the pairs of one region by the values that join the two reductions."""

    def __init__(self, region: Region, uses_of: dict[Value, list[Op]]) -> None:
        self.defs = {r: op for op in region.ops for r in op.results}
        self.uses = uses_of

    def pairs(self) -> list[_Pair]:
        found = []
        for second in kernel_reductions(self.defs):
            if second.op is CombineOp.ADD and second.acc is None:
                pair = self._softmax(second) or self._moments(second)
                if pair is not None:
                    found.append(pair)
        return found

    def _softmax(self, second: TileReduce) -> _Pair | None:
        """sum(exp(x - peak)) with peak the maximum of the same x along the same axis."""
        exp = self.defs.get(second.x)
        if not (isinstance(exp, Math) and exp.fn is Fn.EXP):
            return None
        shifted = self.defs.get(exp.args[0])
        if not (isinstance(shifted, Binary) and shifted.op is Arith.SUB):
            return None
        first = self._reduction(self._through(shifted.rhs), CombineOp.MAX)
        if first is None or first.x != shifted.lhs or first.axis != second.axis or first.acc is not None:
            return None
        return _Pair(OnlineKind.SOFTMAX, first, second, first.results[0], (), keeps=False)

    def _moments(self, second: TileReduce) -> _Pair | None:
        """sum((x - mean)**2) with mean the sum of the same x over its extent, along the same axis."""
        square = self.defs.get(second.x)
        if not (isinstance(square, Binary) and square.op is Arith.MUL and square.lhs == square.rhs):
            return None
        centered = self.defs.get(square.lhs)
        if not (isinstance(centered, Binary) and centered.op is Arith.SUB):
            return None
        mean = self.defs.get(self._through(centered.rhs))
        if not (isinstance(mean, Binary) and mean.op is Arith.DIV):
            return None
        first, extent = self._reduction(mean.lhs, CombineOp.ADD), self.defs.get(mean.rhs)
        if first is None or first.x != centered.lhs or first.axis != second.axis or first.acc is not None:
            return None
        tile = first.x.type
        if not (isinstance(extent, Const) and isinstance(tile, TileType) and extent.value == tile.shape[first.axis]):
            return None
        alone = self.uses.get(first.results[0], []) == [mean]
        return _Pair(OnlineKind.MOMENTS, first, second, mean.results[0], (mean,), keeps=not alone)

    def _through(self, value: Value) -> Value:
        """The value a broadcast stretches, or the value itself."""
        op = self.defs.get(value)
        return op.x if isinstance(op, Broadcast) else value

    def _reduction(self, value: Value, kind: CombineOp) -> TileReduce | None:
        op = self.defs.get(value)
        return op if isinstance(op, TileReduce) and op.op is kind else None


def _lanes_of(value: Value, defs: Mapping[Value, Op]) -> Value:
    """The tile whose valid lanes `value` has.

    A map is valid where its tile operands are, so a map of one tile has that tile's lanes; its other operands are
    scalars, or fills and broadcasts of scalars, which are valid everywhere."""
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


def kernel_reductions(defs: dict[Value, Op]) -> list[TileReduce]:
    """The declared reductions among the defined ops, in definition order."""
    return [op for op in dict.fromkeys(defs.values()) if isinstance(op, TileReduce)]
