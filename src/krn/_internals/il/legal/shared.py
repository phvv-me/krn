"""What the rows of every target share: emitting a vendor node, changing an integer's width, and moving a scalar as the
32-bit words a shuffle carries."""

from ....compiler.dtypes import I32, U1, U32, Kind, sint, uint
from ....compiler.ir import Op as Arith
from ..builder import Builder
from ..context import Refusal
from ..ops import CastKind, Op, VendorOp
from ..types import Type, element
from ..values import Value
from .table import Site

I8, I16 = sint(8), sint(16)
type Field = Value | int | bool | str | tuple[Value, ...]


def emit(b: Builder, cls: type[VendorOp], type_: Type, *fields: Field) -> Value:
    """The result of the vendor node `cls(*fields)`, of `type_`."""
    result = b.value(type_)
    b.emit(cls(*fields, results=(result,)))
    return result


def emit_void(b: Builder, cls: type[VendorOp], *fields: Field) -> None:
    """The vendor node `cls(*fields)`, which defines nothing."""
    b.emit(cls(*fields))


def convert(b: Builder, x: Value, type_: Type) -> Value:
    """`x` as the integer of `type_`: its bits when the width matches, its low bits when `type_` is narrower, its value
    extended when it is wider."""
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
    """The member mask of a collective that names none: every lane of a warp, or the lanes a block under one warp has,
    since a mask that names an absent lane is undefined on NVIDIA."""
    return b.const(-1 if threads >= warp else (1 << threads) - 1, I32)


def precise(op: Op, site: Site) -> bool:
    """Whether the node asks the precise version of its function, as a plain `Math` node does: a node noted
    `("version", "approx")` is the fast form, which these rows do not spell."""
    return dict(op.attrs).get("version", "precise") == "precise"


def lane_tree(op: Op, site: Site) -> bool:
    """Whether a group reduction is the pinned lane tree of a tile reduction, whose float order no hardware sum
    reproduces: its node is noted `("order", "pinned")`."""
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
        return b.cast(x, uint(dtype.bits), CastKind.BITCAST)
    raise Refusal(f"a {dtype.kind} scalar in a lane exchange", f"{dtype} has no 32-bit word form yet")


def words(b: Builder, x: Value) -> tuple[Value, ...]:
    """The bit pattern of a scalar as i32 words, low word first: one word for a value of 32 bits or fewer, and one for
    each 32 bits of a wider one. A bool is the word 0 or 1."""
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
    unsigned = uint(dtype.bits)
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


# the names of `fast.<name>`, the rows of `krn.fast`, that a target spells: its approximate instruction, its libm
# form, or the precise function where it has no fast form
FAST_NAMES = frozenset(
    {
        "sqrt",
        "recip",
        "div",
        "tanh",
        "exp2",
        "rsqrt",
        "exp",
        "exp10",
        "log",
        "log2",
        "log10",
        "sin",
        "cos",
        "tan",
        "pow",
    }
)
