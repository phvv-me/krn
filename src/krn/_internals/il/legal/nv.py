from ....compiler.dtypes import I32, U1, U32
from ....compiler.ir import Op as Arith
from ....facts.targets import NV
from .. import ops
from ..builder import Builder
from ..llvm.math_functions import ROUNDED, ROUNDED_MODE
from ..ops import CombineOp, IndexKind, Op, ShuffleMode, VoteKind
from ..types import INDEX
from ..values import Value
from .nodes import (
    BarrierCountOp,
    NVActiveMask,
    NVBarrierCount,
    NVBarWarpSync,
    NVLibdevice,
    NVMatchAny,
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
from .shared import convert, emit, emit_void, flag, join, member_mask, shuffle_source, words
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
    if named is not None:
        return convert(b, named, I32)
    warp = site.target.warp_size
    full, tail = divmod(site.threads, warp)
    mask = member_mask(b, site.threads, warp)
    if full and tail:
        last = b.eq(b.index(IndexKind.GROUP_ID), b.const(full, INDEX))
        return b.select(last, member_mask(b, tail, warp), mask)
    return mask


@row(ops.Match, "nv.match_any", NV, note="match.any.sync per 32-bit word")
def _match(b: Builder, op: ops.Match, site: Site) -> tuple[Value, ...]:
    """Intersect peer sets so wider scalars must agree in every word."""
    mask = _mask(b, op, site)
    first, *rest = words(b, op.x)
    peers = emit(b, NVMatchAny, U32, mask, first)
    for word in rest:
        peers = b.binary(Arith.AND, peers, emit(b, NVMatchAny, U32, mask, word))
    if op.kind is ops.MatchKind.ALL:
        same = b.eq(peers, convert(b, mask, U32))
        if op.results[0].type == U1:
            return (same,)
        peers = b.select(same, peers, b.const(0, U32))
    return (convert(b, peers, op.results[0].type),)


@row(ops.Shuffle, "nv.shfl_sync", NV, note="shfl.sync by words; the clamp is CUDA's encoding of the width")
def _shuffle(b: Builder, op: ops.Shuffle, site: Site) -> tuple[Value, ...]:
    """Each 32-bit word of `x` is one `shfl.sync`."""
    warp = site.target.warp_size
    width = op.width or warp
    mask = _mask(b, op, site)
    lane, clamp = shuffle_source(b, op, site)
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
    predicates, or whether all or any of them hold."""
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
    kind = NVRedux.of(op.op, unsigned=op.x.type == U32)
    return (emit(b, NVReduxSync, op.x.type, kind, op.x, mask),)


@row(ops.Barrier, "nv.bar_warp_sync", NV, variants={"group"})
def _warp_barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    emit_void(b, NVBarWarpSync, _mask(b, op, site))
    return ()


@row(ops.Math, "nv.libdevice", NV, variants={"exp", "log"})
def _math(b: Builder, op: ops.Math, site: Site) -> tuple[Value, ...]:
    return (emit(b, NVLibdevice, op.results[0].type, op.fn.value, op.args),)


@row(ops.Intrinsic, "nv.libdevice", NV, variants={"libm"})
def _libm(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A libm function by libdevice, `__nv_<name>f`: every name has one."""
    return (emit(b, NVLibdevice, op.results[0].type, op.name.removeprefix("libm."), op.args),)


@row(ops.Intrinsic, "nv.rounded", NV, variants={"rounded"})
def _rounded(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...] | None:
    """`rounded.<op>_<mode>`: the binary32 operation rounded in a named direction, in one instruction."""
    name, _, direction = op.name.removeprefix("rounded.").partition("_")
    if name not in ROUNDED or direction not in ROUNDED_MODE:
        return None
    return (emit(b, NVRounded, op.results[0].type, RoundedOp(name), Rounding(ROUNDED_MODE[direction]), op.args),)
