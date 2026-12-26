from ....compiler.dtypes import I32, U1, U32, Kind, sint, uint
from ....compiler.ir import Op as Arith
from ....facts.targets import Target
from ..builder import Builder
from ..context import Refusal
from ..ops import CastKind, Intrinsic, Math, Op, Shuffle, ShuffleMode, VendorOp, VoteKind
from ..types import Type, element
from ..values import Value
from .table import Site, row

I8, I16 = sint(8), sint(16)
SHUFFLE_MODES = {ShuffleMode.IDX: "idx", ShuffleMode.UP: "up", ShuffleMode.DOWN: "down", ShuffleMode.XOR: "bfly"}
VOTE_MODES = {VoteKind.ALL: "all", VoteKind.ANY: "any", VoteKind.EQ: "uni"}


def emit(b: Builder, name: str, type_: Type, *args: Value, **fields: int | str) -> Value:
    """The result, of `type_`, of the vendor's instruction `name`."""
    result = b.value(type_)
    b.emit(VendorOp(name, args, tuple(fields.items()), results=(result,)))
    return result


def emit_void(b: Builder, name: str, *args: Value, **fields: int | str) -> None:
    """The vendor's instruction `name`, which gives nothing."""
    b.emit(VendorOp(name, args, tuple(fields.items())))


def convert(b: Builder, x: Value, type_: Type) -> Value:
    """`x` as the integer of `type_`: its bits where the widths match, else its low bits or its value."""
    dtype, source = element(type_), element(x.type)
    if source == dtype:
        return x
    if source.bits == dtype.bits:
        kind = CastKind.BITCAST
    elif dtype.bits < source.bits:
        kind = CastKind.WRAP
    else:
        kind = CastKind.CONVERT
    return b.cast(x, dtype, kind)


def member_mask(b: Builder, threads: int, warp: int) -> Value:
    """The member mask of a collective that names none: every lane of a warp or of a smaller block.

    A mask that names an absent lane is undefined on NVIDIA."""
    return b.const(-1 if threads >= warp else (1 << threads) - 1, I32)


def lane_tree(op: Op, site: Site) -> bool:
    """Whether a group reduction is the pinned lane tree of a tile reduction, noted `("order", "pinned")`.

    No hardware sum reproduces its float order."""
    return dict(op.attrs).get("order") == "pinned"


def flag(b: Builder, pred: Value) -> Value:
    """A predicate as a bool: a bool as it is, any other scalar as whether it is nonzero."""
    if pred.type == U1:
        return pred
    return b.binary(Arith.NE, pred, b.const(0, pred.type))


def _pattern(b: Builder, x: Value) -> Value:
    """The bits of a scalar as the unsigned integer of its width."""
    dtype = element(x.type)
    if dtype.kind is Kind.UINT:
        return x
    if dtype.kind in (Kind.SINT, Kind.FLOAT):
        return b.cast(x, uint(dtype.held_bits), CastKind.BITCAST)
    raise Refusal(f"a {dtype.kind} scalar in a lane exchange", f"{dtype} has no 32-bit word form yet")


def shuffle_source(b: Builder, op: Shuffle, site: Site) -> tuple[Value, Value]:
    """The lane that a shuffle reads and its clamp, in PTX's encoding of the width.

    The clamp keeps the lanes of one width-segment together: the spare lanes of the warp in bits 8 up, and the segment's
    last lane (31 for a whole warp) below, which `up` does not take."""
    warp = site.target.warp_size
    clamp = ((warp - (op.width or warp)) << 8) | (0 if op.mode is ShuffleMode.UP else warp - 1)
    return convert(b, op.lane, I32), b.const(clamp, I32)


def shuffled(b: Builder, op: Shuffle, site: Site, name: str) -> tuple[Value, ...]:
    """A shuffle as one instruction `name` for each 32-bit word of `x`."""
    source, mode = shuffle_source(b, op, site), SHUFFLE_MODES[op.mode]
    return (join(b, tuple(emit(b, name, I32, word, *source, mode=mode) for word in words(b, op.x)), op.x.type),)


def libm(name: str, target: type[Target]) -> None:
    """The rows of the functions of a vendor's math library, each spelled as `name`.

    A function that the library lacks is refused when it is printed."""

    def rewrite(b: Builder, op: Math | Intrinsic, site: Site) -> tuple[Value, ...]:
        function = op.fn.value if isinstance(op, Math) else op.name.removeprefix("libm.")
        return (emit(b, name, op.results[0].type, *op.args, function=function),)

    row(Math, name, target, variants={"exp", "log"})(rewrite)
    row(Intrinsic, name, target, variants={"libm"})(rewrite)


def words(b: Builder, x: Value) -> tuple[Value, ...]:
    """The bit pattern of a scalar as i32 words, one for each 32 bits or fewer, low word first.

    A bool is the word 0 or 1."""
    dtype = element(x.type)
    if dtype == U1:
        return (b.cast(x, I32, CastKind.CONVERT),)
    pattern = _pattern(b, x)
    if dtype.bits < 32:
        return (b.cast(b.cast(pattern, U32, CastKind.CONVERT), I32, CastKind.BITCAST),)
    chunks = []
    for shift in range(0, dtype.bits, 32):
        moved = pattern if shift == 0 else b.binary(Arith.SHR, pattern, b.const(shift, pattern.type))
        low = moved if dtype.bits == 32 else b.cast(moved, U32, CastKind.WRAP)
        chunks.append(b.cast(low, I32, CastKind.BITCAST))
    return tuple(chunks)


def join(b: Builder, pieces: tuple[Value, ...], type_: Type) -> Value:
    """The scalar of `type_` whose bit pattern is the i32 `pieces`, the inverse of `words`."""
    dtype = element(type_)
    if dtype == U1:
        return b.cast(pieces[0], U1, CastKind.WRAP)
    unsigned = uint(dtype.held_bits)
    if dtype.bits < 32:
        narrow = b.cast(b.cast(pieces[0], U32, CastKind.BITCAST), unsigned, CastKind.WRAP)
        return narrow if dtype == unsigned else b.cast(narrow, dtype, CastKind.BITCAST)
    whole = b.cast(pieces[0], U32, CastKind.BITCAST)
    if dtype.bits > 32:
        whole = b.cast(whole, unsigned, CastKind.CONVERT)
        for index, piece in enumerate(pieces[1:], start=1):
            high = b.cast(b.cast(piece, U32, CastKind.BITCAST), unsigned, CastKind.CONVERT)
            whole = b.binary(Arith.OR, whole, b.binary(Arith.SHL, high, b.const(32 * index, unsigned)))
    return whole if dtype == unsigned else b.cast(whole, dtype, CastKind.BITCAST)
