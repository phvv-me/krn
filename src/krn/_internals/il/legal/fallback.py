"""The rows every target has: the lowest-ranked form of a node, which a more specific row of a vendor replaces.

A group reduction or scan is a butterfly or a Hillis-Steele ladder of shuffles, in the order today's lane tree fixes
(`nvvm/reduce_tree.py`): a lane's own value is the first operand of every combine, so the order of a float sum and the
NaN a maximum keeps are the same on every target. A target with a native sum (`nv.redux_sync`, `apple.simd_sum`)
replaces it where the mode allows. The planned shuffles these rows emit are legalized in the next round, by the rows of
the target. Nodes a target spells itself stay (`keep`), and an atomic is checked against the target's table.
"""

from ....compiler.dtypes import I32, U32
from ....compiler.ir import Op as Arith
from ....errors import TargetError
from ....facts.targets import Target
from ....frontend.atomic import Strategy, plan
from .. import ops
from ..builder import Builder
from ..context import Refusal
from ..ops import CollectiveScope, CombineOp, IndexKind, ShuffleMode
from ..passes.collectives import combine, identity, merge
from ..types import element
from ..values import Value
from .shared import flag
from .table import Site, keep, row

GROUP = [f"{combine_op.value}.group" for combine_op in CombineOp]


def _width(op: ops.Reduce | ops.Scan, site: Site) -> int:
    """The lanes of one segment: the width a collective names, never wider than the target's group. A lane tree wider
    than the group (the 32 lanes of a pinned tree on a one-lane CPU warp) is a software tree today's printer builds, so
    the IL does not take it yet."""
    warp = site.target.warp_size
    if (width := op.width or warp) > warp:
        raise Refusal(
            f"{op.head} over {width} lanes",
            f"{site.target.arch}'s group has {warp} lane{'s' * (warp != 1)}, and a tree wider than the group is a "
            "software tree of today's printer",
            op.span,
        )
    return width


def _states(op: ops.Reduce) -> list[tuple[Value, ...]]:
    """The values of a reduction grouped by the statistic they belong to: one value for a plain kind, `inputs` of them
    for a pair kind such as SOFTMAX or MOMENTS."""
    states, start = [], 0
    for kind in op.kinds:
        states.append(op.xs[start : start + kind.inputs])
        start += kind.inputs
    return states


@row(
    ops.Reduce,
    "shuffle_butterfly",
    Target,
    variants=[*GROUP, "tuple.group"],
    note="log2(width) rounds of xor shuffles, own state first, one shuffle a value",
)
def _butterfly(b: Builder, op: ops.Reduce, site: Site) -> tuple[Value, ...]:
    """Every lane merges its own state with the state of the lane `offset` away, for `offset` of half the width down to
    1, so each lane ends holding the total of its segment: one xor shuffle for each value and one merge for each
    statistic in a round. A one-lane warp has no round."""
    width = _width(op, site)
    states, offset = _states(op), width // 2
    while offset:
        lane = b.const(offset, I32)
        others = [tuple(b.shuffle(ShuffleMode.XOR, v, lane, width) for v in state) for state in states]
        states = [merge(b, kind, own, other) for kind, own, other in zip(op.kinds, states, others, strict=True)]
        offset //= 2
    return tuple(value for state in states for value in state)


@row(ops.Scan, "shuffle_ladder", Target, variants=GROUP, note="log2(width) rounds of up shuffles, Hillis-Steele")
def _ladder(b: Builder, op: ops.Scan, site: Site) -> tuple[Value, ...]:
    """The inclusive scan of a segment: in the round of `offset`, a lane at least `offset` into its segment combines the
    value of the lane `offset` below it in front of its own. The exclusive scan shifts that by one lane and gives the
    segment's first lane the identity."""
    width = _width(op, site)
    lane = b.binary(Arith.AND, b.index(IndexKind.LANE_ID), b.const(width - 1, I32))
    total, offset = op.x, 1
    while offset < width:
        below = b.shuffle(ShuffleMode.UP, total, b.const(offset, I32), width)
        total = b.select(b.binary(Arith.GE, lane, b.const(offset, I32)), combine(b, op.op, below, total), total)
        offset *= 2
    if op.exclusive:
        start = op.identity or identity(b, op.op, element(op.x.type))
        shifted = b.shuffle(ShuffleMode.UP, total, b.const(1, I32), width)
        total = b.select(b.binary(Arith.EQ, lane, b.const(0, I32)), start, shifted)
    return (total,)


@row(ops.Atomic, "atomic.plan", Target)
def _atomic(b: Builder, op: ops.Atomic, site: Site) -> None:
    """The printer spells an atomic as the native instruction or a compare-and-swap loop, as `frontend.atomic.plan` says
    for the target; the plan that refuses an element type here is a user error, named with the span."""
    chosen = plan(op.op, str(element(op.ptr.type)), site.target)
    if chosen.strategy is Strategy.REFUSED:
        raise TargetError(
            f"atomic.{op.op}",
            site.target.arch,
            chosen.reason,
            "use an element type and an operation this target has, or run on a target that has them",
            span=op.span,
        )


keep(ops.Barrier, "barrier", Target, variants={"block", "device"})
keep(ops.Math, "math", Target)
keep(ops.Intrinsic, "intrinsic", Target)


@row(ops.Vote, "vote_count", Target, variants={"count.group"}, note="the lanes whose flag is set, a sum of 0 and 1")
def _count(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    """The count of the lanes of the group whose predicate holds: the group sum of the flags as integers, which a native
    sum (`redux.sync`, `simd_sum`) spells in one instruction and an exact integer sum cannot differ from."""
    return (b.reduce(CombineOp.ADD, b.cast(flag(b, op.pred), U32), CollectiveScope.GROUP),)
