"""NVIDIA's rows: the lane exchanges, votes, `redux.sync`, barriers and math a planned node becomes on an NV target.

Each row is the decision `nvvm/collectives.py`, `nvvm/dialect.py` and `nvvm/math_functions.py` make today while they
print: which instruction, with what clamp, mask and words. The row builds the operands as planned arithmetic and emits
one vendor node, so the printer only spells it. The matrix rows are in `matrix.py`.
"""

from ....compiler.dtypes import I32, U1, U32
from ....compiler.ir import Op as Arith
from ....facts.targets import NV
from ...nvvm.math_functions import ROUNDED, ROUNDED_MODE
from .. import ops
from ..builder import Builder
from ..ops import CombineOp, IndexKind, Op, ShuffleMode, VoteKind
from ..values import Value
from .nodes import (
    BarrierCountOp,
    NVActiveMask,
    NVBarrierCount,
    NVBarWarpSync,
    NVFast,
    NVLibdevice,
    NVRedux,
    NVReduxSync,
    NVRounded,
    NVShflSync,
    NVShuffle,
    NVVote,
    NVVoteSync,
    RoundedOp,
    Rounding,
)
from .shared import FAST_NAMES, convert, emit, emit_void, flag, join, member_mask, precise, words
from .table import Site, row

SM80 = NV[80]
SHUFFLE_MODES = {
    ShuffleMode.IDX: NVShuffle.IDX,
    ShuffleMode.UP: NVShuffle.UP,
    ShuffleMode.DOWN: NVShuffle.DOWN,
    ShuffleMode.XOR: NVShuffle.BFLY,
}
VOTE_MODES = {VoteKind.ALL: NVVote.ALL, VoteKind.ANY: NVVote.ANY, VoteKind.EQ: NVVote.UNI}
REDUX_OPS = (CombineOp.ADD, CombineOp.MIN, CombineOp.MAX, CombineOp.AND, CombineOp.OR, CombineOp.XOR)
COUNT_OPS = {VoteKind.COUNT: BarrierCountOp.POPC, VoteKind.ALL: BarrierCountOp.AND, VoteKind.ANY: BarrierCountOp.OR}


def _mask(b: Builder, op: Op, site: Site) -> Value:
    """The member mask of a collective: the one it names, as an i32, else the lanes of the block's warp. A block under
    one warp has no lanes above it, and PTX leaves a mask that names an absent lane undefined."""
    named = getattr(op, "mask", None)
    return member_mask(b, site.threads, site.target.warp_size) if named is None else convert(b, named, I32)


@row(ops.Shuffle, "nv.shfl_sync", NV, note="shfl.sync by words; the clamp is CUDA's encoding of the width")
def _shuffle(b: Builder, op: ops.Shuffle, site: Site) -> tuple[Value, ...]:
    """Each 32-bit word of `x` is one `shfl.sync`. The clamp keeps the lanes of one width-segment together: the spare
    lanes of the warp in bits 8 up, and the segment's last lane (31 for a whole warp) below, which `up` does not take.
    A butterfly of a narrower segment reads a partner below the segment in full, so it keeps its own word there."""
    warp = site.target.warp_size
    width = op.width or warp
    mask = _mask(b, op, site)
    lane = convert(b, op.lane, I32)
    clamp = b.const(((warp - width) << 8) | (0 if op.mode is ShuffleMode.UP else warp - 1), I32)
    own = words(b, op.x)
    moved = tuple(emit(b, NVShflSync, I32, SHUFFLE_MODES[op.mode], mask, word, lane, clamp) for word in own)
    if op.mode is ShuffleMode.XOR and width < warp:
        moved = tuple(_inside(b, lane, width, warp, new, old) for new, old in zip(moved, own, strict=True))
    return (join(b, moved, op.x.type),)


def _inside(b: Builder, lane: Value, width: int, warp: int, moved: Value, own: Value) -> Value:
    """`moved` where the butterfly partner `lane_id ^ lane` lies in the lane's segment, else the lane's `own` word."""
    here = b.index(IndexKind.LANE_ID)
    first = b.binary(Arith.AND, here, b.const(warp - width, I32))
    last = b.binary(Arith.OR, first, b.const(width - 1, I32))
    partner = b.binary(Arith.XOR, here, b.binary(Arith.AND, lane, b.const(warp - 1, I32)))
    within = b.binary(Arith.LAND, b.binary(Arith.GE, partner, first), b.binary(Arith.LE, partner, last))
    return b.select(within, moved, own)


@row(ops.Ballot, "nv.vote_sync.ballot", NV, variants={"group"})
def _ballot(b: Builder, op: ops.Ballot, site: Site) -> tuple[Value, ...]:
    mask_bits = emit(b, NVVoteSync, U32, NVVote.BALLOT, _mask(b, op, site), flag(b, op.pred))
    return (convert(b, mask_bits, op.results[0].type),)


@row(ops.Vote, "nv.vote_sync", NV, variants={"all.group", "any.group", "eq.group"})
def _vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    return (emit(b, NVVoteSync, U1, VOTE_MODES[op.kind], _mask(b, op, site), flag(b, op.pred)),)


@row(ops.Vote, "nv.barrier_count", NV, variants={"count.block", "all.block", "any.block"})
def _block_vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    """The block vote the counting barrier spells in one instruction (`barrier0.popc`, `.and`, `.or`): the count of the
    predicates, or whether all or any of them hold. A target without it has the vote expanded into group operations and
    shared slots by the collectives pass, which asks `spells_directly` whether to keep the vote."""
    total = emit(b, NVBarrierCount, I32, COUNT_OPS[op.kind], b.cast(flag(b, op.pred), I32))
    if op.kind is VoteKind.COUNT:
        return (convert(b, total, U32),)
    return (b.binary(Arith.NE, total, b.const(0, I32)),)


def _full_width(op: ops.Reduce, site: Site) -> bool:
    return op.width in (None, site.target.warp_size)


@row(
    ops.Reduce,
    "nv.redux_sync",
    NV,
    minimum=SM80,
    variants=[f"{combine}.group" for combine in REDUX_OPS],
    dtypes=(I32, U32),
    guard=lambda op, site: _full_width(op, site),
    note="redux.sync over 32-bit integers (sm_80)",
)
def _redux(b: Builder, op: ops.Reduce, site: Site) -> tuple[Value, ...]:
    """One `redux.sync` over the lanes executing the call. A minimum or maximum of an unsigned value is the unsigned
    instruction. A partial warp names its own lanes, since a full mask names lanes that never execute, which PTX leaves
    undefined."""
    named = getattr(op, "mask", None)
    mask = emit(b, NVActiveMask, I32) if named is None else convert(b, named, I32)
    (x,) = op.xs
    combine = op.kinds[0].combine  # the variant is a plain one-value reduction, so it has one
    assert combine is not None
    return (emit(b, NVReduxSync, x.type, NVRedux.of(combine, unsigned=x.type == U32), x, mask),)


@row(ops.Barrier, "nv.bar_warp_sync", NV, variants={"group"})
def _warp_barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    emit_void(b, NVBarWarpSync, _mask(b, op, site))
    return ()


@row(ops.Math, "nv.libdevice", NV, variants={"exp", "log"}, guard=precise, note="the precise version only")
def _math(b: Builder, op: ops.Math, site: Site) -> tuple[Value, ...]:
    return (emit(b, NVLibdevice, op.results[0].type, op.fn.value, op.args),)


@row(ops.Intrinsic, "nv.libdevice", NV, variants={"libm"})
def _libm(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A libm function by libdevice, `__nv_<name>f`: every name has one."""
    return (emit(b, NVLibdevice, op.results[0].type, op.name.removeprefix("libm."), op.args),)


@row(ops.Intrinsic, "nv.fast", NV, variants={"fast"})
def _fast(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...] | None:
    """A fast row: NVIDIA's approximate instruction (`sqrt.approx`, `rcp.approx.ftz`, `tanh.approx`, `ex2.approx`,
    `rsqrt.approx`, `fdividef`) or libdevice's `__nv_fast_*` form. A name outside the fast rows stays as it is."""
    function = op.name.removeprefix("fast.")
    if function not in FAST_NAMES:
        return None
    return (emit(b, NVFast, op.results[0].type, function, op.args),)


@row(ops.Intrinsic, "nv.rounded", NV, variants={"rounded"})
def _rounded(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...] | None:
    """`rounded.<op>_<mode>`: the binary32 operation rounded in a named direction, in one instruction."""
    name, _, direction = op.name.removeprefix("rounded.").partition("_")
    if name not in ROUNDED or direction not in ROUNDED_MODE:
        return None
    return (emit(b, NVRounded, op.results[0].type, RoundedOp(name), Rounding(ROUNDED_MODE[direction]), op.args),)
