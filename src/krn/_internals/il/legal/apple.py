"""Apple's rows: the lane exchanges, votes, simdgroup sums and scans, barriers and math a planned node becomes on an
Apple target. They are the decisions `dialect.AIR` and `frontend/groups/warp.py` make today while they print. The
matrix rows are in `matrix.py`."""

from ....compiler.contract import Reproducibility
from ....compiler.dtypes import F16, F32, I32, U8, U16, U32, U64
from ....compiler.ir import Fn
from ....compiler.ir import Op as Arith
from ....errors import TargetError
from ....facts.targets import Apple
from .. import ops
from ..builder import Builder
from ..ops import IndexKind, Op, ShuffleMode, VoteKind
from ..values import Value
from .nodes import (
    AppleFast,
    AppleMath,
    AppleSimdBallot,
    AppleSimdgroupBarrier,
    AppleSimdPrefixExclusiveSum,
    AppleSimdShuffle,
    AppleSimdSum,
)
from .shared import FAST_NAMES, I8, I16, convert, emit, emit_void, flag, join, lane_tree, precise, words
from .table import Site, row

INTEGERS = (U32, I32, U16, I16, U8, I8)  # the integers `simd_sum` and `simd_prefix_exclusive_sum` take
FLOATS = (F32, F16)
FAST = frozenset({"exp", "exp2", "log2", "sin", "cos", "rsqrt"})  # the fast rows Metal spells as `air.fast_*`
WHOLE = 0xFFFFFFFF


def _whole_warp(op: Op, site: Site, what: str) -> None:
    """Metal's simdgroup votes and barrier cover all 32 lanes, so a collective that names a narrower member mask has no
    form here."""
    named = getattr(op, "mask", None)
    if named is None:
        return
    value = site.consts.get(named)
    if value is None or int(value) & WHOLE != WHOLE:
        raise TargetError(
            f"{what} under a partial member mask",
            site.target.arch,
            "Metal's simdgroup votes cover all 32 lanes, and this one names a partial mask",
            "vote across the whole warp, with every lane in the mask",
            span=op.span,
        )


def _full_width(op: Op, site: Site) -> bool:
    return getattr(op, "width", None) in (None, site.target.warp_size)


@row(
    ops.Shuffle,
    "apple.simd_shuffle",
    Apple,
    note="simd_shuffle by words; a narrower segment or a per-lane delta is emulated",
)
def _shuffle(b: Builder, op: ops.Shuffle, site: Site) -> tuple[Value, ...]:
    """Metal's simd shuffles reach every lane of the 32-lane simdgroup, so a whole-warp shuffle whose lane every lane
    shares is one of them. A narrower segment is emulated: the source lane is computed as CUDA computes it, and a lane
    whose source falls outside its segment keeps its own value. Metal reads the delta of `up`, `down` and `xor` as one
    value, so a per-lane operand goes through the index form with each lane's own source lane instead."""
    warp = site.target.warp_size
    width = op.width or warp
    lane = convert(b, op.lane, U32)
    uniform = site.uniform(op.lane)
    moved = []
    for word in words(b, op.x):
        if uniform and width == warp:
            mode, operand, inside = (
                op.mode,
                (b.binary(Arith.AND, lane, b.const(warp - 1, U32)) if op.mode is ShuffleMode.IDX else lane),
                None,
            )
        else:
            source, inside = _source(b, op.mode, lane, warp, width)
            if uniform:
                mode, operand = op.mode, (source if op.mode is ShuffleMode.IDX else lane)
            else:
                mode, operand = ShuffleMode.IDX, b.binary(Arith.AND, source, b.const(warp - 1, U32))
        shuffled = emit(b, AppleSimdShuffle, I32, mode, word, convert(b, operand, I16))
        moved.append(shuffled if inside is None else b.select(inside, shuffled, word))
    return (join(b, tuple(moved), op.x.type),)


def _source(b: Builder, mode: ShuffleMode, lane: Value, warp: int, width: int) -> tuple[Value, Value | None]:
    """The source lane of a shuffle of `mode` within segments of `width` lanes, and the bool that the source lies inside
    the segment (None where it always does): `idx` reads the lane its operand names in the segment, `down` and `up` the
    lane `lane` above and below, and `xor` the lane `lane` has its bits xored with, when that stays in the segment."""
    own = convert(b, b.index(IndexKind.LANE_ID), U32)
    spare = b.const(warp - width, U32)
    last = b.const(width - 1, U32)
    position = b.binary(Arith.AND, own, last)
    match mode:
        case ShuffleMode.IDX:
            return b.binary(Arith.OR, b.binary(Arith.AND, own, spare), b.binary(Arith.AND, lane, last)), None
        case ShuffleMode.DOWN:
            return b.add(own, lane), b.binary(Arith.LE, b.add(position, lane), last)
        case ShuffleMode.UP:
            return b.sub(own, lane), b.binary(Arith.GE, position, lane)
        case ShuffleMode.XOR:
            source = b.binary(Arith.XOR, own, lane)
            same = b.binary(Arith.EQ, b.binary(Arith.AND, source, spare), b.binary(Arith.AND, own, spare))
            return source, same


@row(ops.Ballot, "apple.simd_ballot", Apple, variants={"group"})
def _ballot(b: Builder, op: ops.Ballot, site: Site) -> tuple[Value, ...]:
    """Metal's simdgroup ballot is the 64-bit mask of the 32 lanes, taken at the type the ballot asks for."""
    _whole_warp(op, site, "a warp ballot")
    return (convert(b, emit(b, AppleSimdBallot, U64, flag(b, op.pred)), op.results[0].type),)


@row(ops.Vote, "apple.simd_ballot.vote", Apple, variants={"all.group", "any.group", "eq.group"})
def _vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    """`all` is the ballot of the negated flags being empty, `any` the ballot being non-empty, and `eq` the ballot being
    empty or full: exact for the whole warp, the only mask a simdgroup vote covers."""
    _whole_warp(op, site, f"a warp {op.kind}")
    pred = flag(b, op.pred)
    zero = b.const(0, U64)
    match op.kind:
        case VoteKind.ALL:
            return (b.binary(Arith.EQ, emit(b, AppleSimdBallot, U64, b.unary(Arith.NOT, pred)), zero),)
        case VoteKind.ANY:
            return (b.binary(Arith.NE, emit(b, AppleSimdBallot, U64, pred), zero),)
        case _:
            ballot = emit(b, AppleSimdBallot, U64, pred)
            return (
                b.binary(Arith.LOR, b.binary(Arith.EQ, ballot, zero), b.binary(Arith.EQ, ballot, b.const(WHOLE, U64))),
            )


@row(
    ops.Reduce,
    "apple.simd_sum",
    Apple,
    variants={"add.group"},
    dtypes=INTEGERS,
    guard=lambda op, site: _full_width(op, site),
    note="simd_sum over 8, 16 and 32-bit integers",
)
@row(
    ops.Reduce,
    "apple.simd_sum.native",
    Apple,
    variants={"add.group"},
    dtypes=FLOATS,
    modes={Reproducibility.NATIVE},
    guard=lambda op, site: _full_width(op, site) and not lane_tree(op, site),
    note="the hardware float sum adds in its own pairwise order, so a pinned lane tree keeps the butterfly",
)
def _sum(b: Builder, op: ops.Reduce, site: Site) -> tuple[Value, ...]:
    (x,) = op.xs
    return (emit(b, AppleSimdSum, x.type, x),)


@row(
    ops.Scan,
    "apple.simd_prefix_exclusive_sum",
    Apple,
    variants={"add.group"},
    dtypes=INTEGERS,
    guard=lambda op, site: _full_width(op, site),
)
def _prefix(b: Builder, op: ops.Scan, site: Site) -> tuple[Value, ...]:
    """The exclusive prefix sum is one instruction, and the inclusive one adds the lane's own operand."""
    before = emit(b, AppleSimdPrefixExclusiveSum, op.x.type, op.x)
    return (before if op.exclusive else b.add(before, op.x),)


@row(ops.Barrier, "apple.simdgroup_barrier", Apple, variants={"group"})
def _barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    """Metal's simdgroup barrier waits for every lane of the simdgroup, with the device and threadgroup memory flags."""
    emit_void(b, AppleSimdgroupBarrier)
    return ()


@row(ops.Math, "apple.math", Apple, variants={"exp", "log"}, guard=precise, note="the precise version only")
def _math(b: Builder, op: ops.Math, site: Site) -> tuple[Value, ...]:
    return (emit(b, AppleMath, op.results[0].type, op.fn.value, op.args),)


@row(ops.Intrinsic, "apple.math.libm", Apple, variants={"libm"})
def _libm(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A libm function by Metal's precise `air.<name>.f32`; a name Metal has no form of is refused when printed."""
    return (emit(b, AppleMath, op.results[0].type, op.name.removeprefix("libm."), op.args),)


@row(ops.Intrinsic, "apple.fast", Apple, variants={"fast"})
def _fast(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...] | None:
    """The fast rows Metal has (`air.fast_exp`, `exp2`, `log2`, `sin`, `cos`, `rsqrt`) are its own instructions. The
    others are precise here, as the Metal library has no fast form of them: square root, reciprocal and division are
    planned arithmetic, and the rest are the precise function."""
    function = op.name.removeprefix("fast.")
    if function not in FAST_NAMES:
        return None
    result = op.results[0].type
    match function:
        case _ if function in FAST:
            return (emit(b, AppleFast, result, function, op.args),)
        case "sqrt":
            return (b.math(Fn.SQRT, *op.args),)
        case "recip":
            return (b.div(b.const(1.0, result), op.args[0]),)
        case "div":
            return (b.div(*op.args),)
        case _:
            return (emit(b, AppleMath, result, function, op.args),)
