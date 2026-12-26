import math

from ....compiler.dtypes import BF16, F4E2M1, F16, F32, I32, I64, U8, U32, Dtype, fp, uint
from ....compiler.ir import Op as Arith
from ....compiler.narrow import FORMATS, SCALES
from ....constants import TILE_SIDE
from ....facts.targets import NV, Apple, Feature, Target
from ....facts.targets import Dtype as Token
from .. import ops
from ..builder import Builder
from ..ops import CastKind, IndexKind
from ..types import FragRole, FragType, Space, Type, VecType, VendorType, element
from ..values import Value
from .shared import I8, convert, emit, emit_void
from .table import Site, row

SM80 = NV[80]
SM89 = NV[89]
UNIT = (Feature.TENSOR_CORE,)
WHOLE = (*UNIT, Feature.TENSOR_OPS)
OPERANDS = (F16, BF16)
NARROW = (fp(4, 3), fp(5, 2), fp(3, 2), fp(2, 3), F4E2M1)
BLOCKS = (F16, BF16, F32)
TILES = (F16, BF16, I8)
ANY_COLUMNS = -1
APPLE_BLOCK = (8, 8)
CROSSED = (FragRole.AT, FragRole.BT)
LDMATRIX_BYTES = ("sm_120a", "sm_121a")


def fragment_type(frag: Type, target: Target) -> Type:
    """The legal type of a planned fragment on `target`: the lane's registers as a vector on NVIDIA, one opaque block on
    Apple. A fragment of Apple's tile unit is the lane's elements of a sum, and an operand stays where it lies."""
    assert isinstance(frag, FragType), f"{frag} is not a fragment type"
    if isinstance(target, Apple):
        shape = (frag.rows, frag.cols)
        if not _tiled(frag):
            return VendorType("apple.simdgroup_matrix", frag.dtype, APPLE_BLOCK)
        lanes = VecType(math.prod(shape) // target.warp_size, frag.dtype)
        return lanes if frag.role is FragRole.C else tile_type(frag.dtype)
    match frag.role:
        case FragRole.A | FragRole.AT:
            return VecType(4, I32)
        case FragRole.B | FragRole.BT:
            return VecType(2, I32)
        case FragRole.C:
            return VecType(4, frag.dtype)
        case FragRole.SA | FragRole.SB:
            return I32


def tile_columns(tile: Value) -> int:
    """The columns `tile` has in memory, ANY_COLUMNS where only the launch knows them or a lane holds it."""
    return tile.type.shape[0] if isinstance(tile.type, VendorType) else ANY_COLUMNS


def tile_type(dtype: Dtype, columns: int = ANY_COLUMNS) -> VendorType:
    """The type of a tile that `matmul2d` reads where it lies, with the columns every such tile has."""
    return VendorType("apple.tile", dtype, (columns,))


def _tiled(frag: Type) -> bool:
    """Whether a fragment belongs to a product of whole tiles, which `matmul2d` multiplies where they lie."""
    return isinstance(frag, FragType) and TILE_SIDE in (frag.rows, frag.cols)


@row(ops.FragZero, "frag.zero", NV, Apple, requires=UNIT)
def _zero(b: Builder, op: ops.FragZero, site: Site) -> tuple[Value, ...] | None:
    """A zero fragment stays a node of the legal stage, with the vector or block type of its target, which the printer
    spells as zero registers."""
    if not isinstance(op.results[0].type, FragType):
        return None
    zero = b.value(fragment_type(op.results[0].type, site.target))
    b.emit(ops.FragZero(results=(zero,)))
    return (zero,)


class Lane:
    """The calling lane's place in a fragment, in the type of the fragment's offset."""

    def __init__(self, b: Builder, op: ops.FragLoad | ops.FragStore) -> None:
        self.b, self.type = b, op.offset.type
        self.index = b.cast(b.index(IndexKind.LANE_ID), self.type)

    def bits(self, shift: int = 0, *, mask: int = 0, scale: int = 1) -> Value:
        """`scale * ((lane >> shift) & mask)`. A mask of 0 keeps every bit."""
        factor = self.const(scale) if scale != 1 else None
        found = self.b.binary(Arith.SHR, self.index, self.const(shift)) if shift else self.index
        if mask:
            found = self.b.binary(Arith.AND, found, self.const(mask))
        return found if factor is None else self.b.mul(factor, found)

    def const(self, number: int) -> Value:
        return self.b.const(number, self.type)


def _index(b: Builder, offset: Value, stride: Value, row_term: Value, column: Value) -> Value:
    """`offset + row * stride + column`, in the type of `offset`."""
    return b.add(b.add(offset, b.mul(row_term, convert(b, stride, offset.type))), column)


@row(ops.FragLoad, "nv.ldmatrix.a", NV, minimum=SM80, requires=UNIT, variants={"a"}, dtypes=(*OPERANDS, *NARROW))
def _ldmatrix_a(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 16 by 16 halves, or 16 by 32 bytes, of the A block by `ldmatrix.x4`: lane `l` names the 16-byte row
    `(l & 7) + 8 * ((l >> 3) & 1)` and the half `16 / elem_bytes * (l >> 4)` elements along it, and the four registers
    it gets are the four A registers."""
    lane = Lane(b, op)
    rows = b.add(
        lane.bits(mask=7),
        lane.bits(3, mask=1, scale=8),
    )
    columns = lane.bits(4, scale=16 // element(op.ptr.type).storage_bytes)
    source = b.ptr_add(op.ptr, _index(b, op.offset, op.stride, rows, columns))
    return (emit(b, "nv.ldmatrix", VecType(4, I32), source, count=4, trans=False),)


@row(ops.FragLoad, "nv.ldmatrix.b", NV, minimum=SM80, requires=UNIT, variants={"b"}, dtypes=OPERANDS)
def _ldmatrix_b(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 16x8 B block, a logical [k][n] tile, by `ldmatrix.x2.trans`: lane `l` names the 16-byte row `l & 15`."""
    lane = Lane(b, op)
    rows = lane.bits(mask=15)
    source = b.ptr_add(op.ptr, _index(b, op.offset, op.stride, rows, lane.const(0)))
    return (emit(b, "nv.ldmatrix", VecType(2, I32), source, count=2, trans=True),)


@row(ops.FragLoad, "nv.ldmatrix.bytes", NV, archs=LDMATRIX_BYTES, requires=UNIT, variants={"b"}, dtypes=NARROW)
def _ldmatrix_bytes(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 32x8 B block of bytes, a logical [k][n] tile, by `ldmatrix.m16n16.x2.trans.b8`, which reads 16 columns from a
    16-byte boundary: lane `l` names the 16-byte row `l` of the tile's 32 rows of k, and gets the 4 consecutive k of its
    column `l >> 2` and rows `4 * (l & 3)`, in registers 0 and 2 for the first 8 columns and 1 and 3 for the next 8. A
    block that starts 8 bytes past a boundary reads from the boundary before it and takes the second 8."""
    lane = Lane(b, op)
    second = b.binary(Arith.AND, op.offset, lane.const(8))
    source = b.ptr_add(op.ptr, _index(b, b.sub(op.offset, second), op.stride, lane.index, lane.const(0)))
    words = emit(b, "nv.ldmatrix_bytes", VecType(4, I32), source, count=2)
    odd = b.binary(Arith.NE, second, lane.const(0))
    return (b.pack([b.select(odd, b.extract(words, 1 + 2 * half), b.extract(words, 2 * half)) for half in (0, 1)]),)


@row(ops.FragLoad, "nv.lds.bytes", NV, minimum=SM89, requires=UNIT, variants={"b"}, dtypes=NARROW[:2])
def _bytes_b(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 32x8 B block of bytes, a logical [k][n] tile, as each lane gathers it: no `ldmatrix` before sm_120a turns
    bytes, so lane `l` reads its column `l >> 2` at the rows `4 * (l & 3) + i` and 16 more, and packs four bytes into
    each of its two B registers."""
    lane = Lane(b, op)
    column = lane.bits(2)
    first = lane.bits(mask=3, scale=4)
    words = []
    for half in (0, 16):
        placed = []
        for i in range(4):
            index = _index(b, op.offset, op.stride, b.add(first, lane.const(half + i)), column)
            byte = b.cast(b.cast(b.load(op.ptr, index), U8, CastKind.BITCAST), U32, CastKind.CONVERT)
            placed.append(byte if i == 0 else b.binary(Arith.SHL, byte, b.const(8 * i, U32)))
        word = placed[0]
        for byte in placed[1:]:
            word = b.binary(Arith.OR, word, byte)
        words.append(b.cast(word, I32, CastKind.BITCAST))
    return (b.pack(words),)


@row(ops.FragLoad, "nv.ldmatrix.bt", NV, minimum=SM89, requires=UNIT, variants={"bt"}, dtypes=NARROW)
def _ldmatrix_bt(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 32x8 B block of bytes from a stage of 8 columns of n, each a row of 32 k, by `ldmatrix.x2`: lane `l` names
    the 16-byte row of column `l & 7` at the byte `16 * ((l >> 3) & 1)`, and gets the 4 consecutive k of its column
    `l >> 2` at rows `4 * (l & 3)` (register 0) and 16 more (register 1), as the B registers are."""
    lane = Lane(b, op)
    column = lane.bits(mask=7)
    half = lane.bits(3, mask=1, scale=16)
    source = b.ptr_add(op.ptr, _index(b, op.offset, op.stride, column, half))
    return (emit(b, "nv.ldmatrix", VecType(2, I32), source, count=2, trans=False),)


def _word(b: Builder, ptr: Value, index: Value, count: int, bits: int) -> Value:
    """The low `bits` of each of the `count` bytes from `ptr[index]`, packed in a 32-bit register, the first lowest."""
    word, pattern = None, uint(element(ptr.type).held_bits)
    for i in range(count):
        byte = b.load(ptr, index if i == 0 else b.add(index, b.const(i, index.type)))
        field = b.cast(b.cast(byte, pattern, CastKind.BITCAST), U32, CastKind.CONVERT)
        if bits < 8:
            field = b.binary(Arith.AND, field, b.const((1 << bits) - 1, U32))
        placed = field if i == 0 else b.binary(Arith.SHL, field, b.const(bits * i, U32))
        word = placed if word is None else b.binary(Arith.OR, word, placed)
    assert word is not None, "a register packs at least one byte"
    return b.cast(word, I32, CastKind.BITCAST)


def _scale_register(b: Builder, op: ops.FragLoad, row: Value, count: int) -> Value:
    """The `count` scales from `row` of a stage of scale bytes in the low bytes of a 32-bit register, the scale of the
    first run of k in byte 0: one (`scale_vec::1X`), two (`2X`) or four (`4X`). The unit takes a scale without a sign
    (`ue4m3`, whose top bit PTX asks to be zero), so the sign bit of a signed type is cleared and a scale is read as
    its magnitude on every card."""
    register = _word(b, op.ptr, _index(b, op.offset, op.stride, row, b.const(0, op.offset.type)), count, 8)
    if not element(op.ptr.type).signed:
        return register
    return b.binary(Arith.AND, register, b.const(0x7F7F7F7F, I32))


def _frag(op: ops.FragLoad) -> FragType:
    frag = op.results[0].type
    assert isinstance(frag, FragType), f"{frag} is not a fragment type"
    return frag


@row(ops.FragLoad, "nv.scale.a", NV, minimum=SM80, requires=UNIT, variants={"sa"}, dtypes=SCALES)
def _scale_a(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The scales of the 16 rows of A for a block-scaled `mma.sync`: lane `l` supplies the row `(l >> 2) + 8 * (l & 1)`,
    whose scales of the instruction's runs of k are the low bytes of its register."""
    lane = Lane(b, op)
    row_of = b.add(lane.bits(2), lane.bits(mask=1, scale=8))
    return (_scale_register(b, op, row_of, _frag(op).cols),)


@row(ops.FragLoad, "nv.scale.b", NV, minimum=SM80, requires=UNIT, variants={"sb"}, dtypes=SCALES)
def _scale_b(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The scales of the 8 columns of B for a block-scaled `mma.sync`: lane `l` supplies the column `l >> 2`."""
    lane = Lane(b, op)
    return (_scale_register(b, op, lane.bits(2), _frag(op).rows),)


def _packed(op: ops.FragLoad, site: Site) -> bool:
    """Whether the fragment feeds an instruction that reads codes narrower than a byte, packed in its registers: one
    of the target's block-scaled forms of that depth says so."""
    frag = _frag(op)
    code = Token(str(frag.dtype))
    forms = site.target.matrix_scalings(code, code)
    return any(form.code_bits < 8 and form.depth in (frag.rows, frag.cols) for form in forms)


@row(
    ops.FragLoad,
    "nv.lds.codes.a",
    NV,
    archs=LDMATRIX_BYTES,
    requires=UNIT,
    variants={"a"},
    dtypes=(F4E2M1,),
    guard=_packed,
)
def _codes_a(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 16 by 64 A block of 4-bit codes from a stage that holds one a byte, as each lane packs it: lane `l` reads
    the 8 codes from column `8 * (l & 3)` of the rows `l >> 2` (registers 0 and 2) and 8 more (1 and 3), and the same
    32 columns on (registers 2 and 3)."""
    lane = Lane(b, op)
    row_of = lane.bits(2)
    first = lane.bits(mask=3, scale=8)

    def codes(register: int) -> Value:
        row_term, column = b.add(row_of, lane.const(8 * (register & 1))), b.add(first, lane.const(32 * (register >> 1)))
        return _word(b, op.ptr, _index(b, op.offset, op.stride, row_term, column), 8, 4)

    return (b.pack([codes(register) for register in range(4)]),)


@row(
    ops.FragLoad,
    "nv.lds.codes.bt",
    NV,
    archs=LDMATRIX_BYTES,
    requires=UNIT,
    variants={"bt"},
    dtypes=(F4E2M1,),
    guard=_packed,
)
def _codes_bt(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 64 by 8 B block of 4-bit codes from a stage of 8 columns of n, each a row of 64 k held one a byte: lane `l`
    reads the 8 codes from the k `8 * (l & 3)` of its column `l >> 2` (register 0) and 32 more (register 1)."""
    lane = Lane(b, op)
    column = lane.bits(2)
    first = lane.bits(mask=3, scale=8)
    return (
        b.pack(
            [
                _word(b, op.ptr, _index(b, op.offset, op.stride, column, b.add(first, lane.const(half))), 8, 4)
                for half in (0, 32)
            ]
        ),
    )


@row(ops.Mma, "nv.mma_sync", NV, minimum=SM80, requires=UNIT, dtypes=OPERANDS)
def _mma_sync(b: Builder, op: ops.Mma, site: Site) -> tuple[Value, ...]:
    """`mma.sync.aligned.m16n8k16` of the A and B registers into the f32 accumulator registers."""
    assert site.source is not None and isinstance(site.source, ops.Mma)
    return (emit(b, "nv.mma_sync", op.c.type, op.a, op.b, op.c, operand=str(_frag_dtype(site.source.a))),)


@row(ops.Mma, "nv.mma_sync.narrow", NV, minimum=SM89, requires=UNIT, dtypes=NARROW)
def _mma_sync_narrow(b: Builder, op: ops.Mma, site: Site) -> tuple[Value, ...]:
    """`mma.sync.aligned.m16n8k32` of the A and B registers of narrow floats into the f32 accumulator registers: one
    byte an element, so an A register holds 4 of its 16 elements and a B register 4 of its 8."""
    assert site.source is not None and isinstance(site.source, ops.Mma)
    lhs, rhs = (_frag_dtype(operand) for operand in (site.source.a, site.source.b))
    instruction = site.target.matrix_instruction(Token(str(lhs)), Token(str(rhs)))
    assert instruction is not None, f"{site.target.arch} has no matrix instruction for {lhs} by {rhs}"
    return (emit(b, "nv.mma_text", op.c.type, op.a, op.b, op.c, instruction=instruction, code_bits=8),)


def _frag_dtype(frag: Value) -> Dtype:
    assert isinstance(frag.type, FragType), f"{frag.type} is not a fragment type"
    return frag.type.dtype


@row(ops.FragStore, "nv.mma_store_c", NV, minimum=SM80, requires=UNIT, dtypes=(F32,))
def _store_c(b: Builder, op: ops.FragStore, site: Site) -> tuple[Value, ...]:
    """The accumulator's four f32 registers of a lane stored at their elements, converted to the pointer's type where it
    is another: register `r` is the row `l // 4 + 8 * (r >> 1)` and the column `2 * (l % 4) + (r & 1)` of the 16x8
    block."""
    stored = element(op.ptr.type)
    lane = Lane(b, op)
    group = lane.bits(2)
    column = lane.bits(mask=3, scale=2)
    for register in range(4):
        rows = b.add(group, lane.const(8 * (register >> 1)))
        index = _index(b, op.offset, op.stride, rows, b.add(column, lane.const(register & 1)))
        value = b.extract(op.frag, register)
        b.store(op.ptr, index, value if stored == F32 else b.cast(value, stored))
    return ()


@row(ops.FragLoad, "apple.simdgroup_load", Apple, requires=UNIT, variants={"a", "b", "bt"}, dtypes=BLOCKS)
def _simdgroup_load(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """An 8x8 block read where the pointer points, shared or global.

    Apple loads fragments straight from device memory with no shared tile, which the matrix pass chooses by the space
    of the pointer it gives. A `BT` block is read transposed, from a stage that holds the right operand as n rows of
    k."""
    kind = op.results[0].type
    assert isinstance(kind, FragType), "a fragment load yields a fragment"
    block = fragment_type(kind, site.target)
    source = b.ptr_add(op.ptr, op.offset)
    held = {"elem": str(element(op.ptr.type)), "transposed": kind.role is FragRole.BT}
    return (emit(b, "apple.simdgroup_load", block, source, convert(b, op.stride, I64), **held),)


@row(ops.Mma, "apple.simdgroup_multiply_accumulate", Apple, requires=UNIT, dtypes=BLOCKS)
def _simdgroup_mul_acc(b: Builder, op: ops.Mma, site: Site) -> tuple[Value, ...]:
    return (emit(b, "apple.simdgroup_multiply_accumulate", op.c.type, op.a, op.b, op.c),)


@row(ops.FragStore, "apple.simdgroup_store", Apple, requires=UNIT, dtypes=(F32,))
def _simdgroup_store(b: Builder, op: ops.FragStore, site: Site) -> tuple[Value, ...]:
    emit_void(b, "apple.simdgroup_store", op.frag, b.ptr_add(op.ptr, op.offset), convert(b, op.stride, I64))
    return ()


@row(ops.FragLoad, "apple.tile", Apple, requires=WHOLE, dtypes=TILES, guard=lambda op, _: _tiled(op.results[0].type))
def _tile(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The tile named, not read: the multiply reads it, by its extents as it lies in memory."""
    kind = op.results[0].type
    assert isinstance(kind, FragType), "a fragment load yields a fragment"
    extents = op.extents or (b.const(kind.rows, I32), b.const(kind.cols, I32))
    known = [int(site.consts.get(x, ANY_COLUMNS)) for x in op.extents] or [kind.rows, kind.cols]
    crossed = kind.role in CROSSED
    rows, columns = reversed(extents) if crossed else extents
    legal = tile_type(kind.dtype, known[0] if crossed else known[1])
    source, sizes = b.ptr_add(op.ptr, op.offset), (convert(b, x, I32) for x in (op.stride, rows, columns))
    return (emit(b, "apple.tile", legal, source, *sizes, elem=str(kind.dtype)),)


@row(
    ops.Mma,
    "apple.tile_multiply_accumulate",
    Apple,
    requires=WHOLE,
    dtypes=TILES,
    guard=lambda op, _: _tiled(op.c.type),
)
def _tile_mul_acc(b: Builder, op: ops.Mma, site: Site) -> tuple[Value, ...]:
    planned = site.source
    assert isinstance(planned, ops.Mma), "the row of a product sees the product"
    left, right = planned.a.type, planned.b.type
    assert isinstance(left, FragType), "a product multiplies fragments"
    assert isinstance(right, FragType), "a product multiplies fragments"
    crossed = left.role in CROSSED, right.role in CROSSED
    shared = left.space is Space.SHARED, right.space is Space.SHARED
    shape = TILE_SIDE, TILE_SIDE, left.cols
    return (tile_product(b, op.c.type, (op.a, op.b, op.c), (left.dtype, right.dtype), shape, crossed, shared),)


def tile_product(
    b: Builder,
    kind: Type,
    operands: tuple[Value, ...],
    dtypes: tuple[Dtype, Dtype],
    shape: tuple[int, int, int],
    crossed: tuple[bool, bool],
    shared: tuple[bool, bool],
) -> Value:
    """`a @ b`, plus `c` where `operands` hold one, by one SIMD-group (`matmul2d`), of a sum of `shape`: rows, columns
    and depth.

    Each lane holds an even share of the elements of the sum, and of an `a` that is a vector of registers.

    crossed: which tiles lie in memory transposed.
    shared: which lie in the block's shared memory, not the device's."""
    held: dict[str, int | str] = {}
    for side, value, dtype, across, near in zip("ab", operands, dtypes, crossed, shared, strict=False):
        columns = tile_columns(value)
        held |= {
            f"{side}_elem": str(dtype),
            f"{side}_crossed": across,
            f"{side}_shared": near,
            f"{side}_columns": columns,
        }
    rows, columns, depth = shape
    name = "apple.tile_multiply_accumulate"
    return emit(b, name, kind, *operands, rows=rows, columns=columns, depth=depth, **held)


def tile_places(b: Builder, count: int, elem: str, rows: int, columns: int, depth: int) -> Value:
    """The column and the row of each element the calling lane holds of a sum of `rows` by `columns` over `depth`.

    The device decides them by the type of the tiles, whose elements are `elem`."""
    return emit(b, "apple.tile_places", VecType(count, I32), elem=elem, rows=rows, columns=columns, depth=depth)


def _places(b: Builder, kind: VecType, wide: Dtype) -> Value:
    """The column and the row of each element a lane holds of a whole tile's sum, as integers of `wide`."""
    both = 2 * kind.n
    places = tile_places(b, both, "f16", TILE_SIDE, TILE_SIDE, TILE_SIDE)
    return b.cast(places, VecType(both, wide))


@row(
    ops.FragScale,
    "apple.tile_scale",
    Apple,
    requires=WHOLE,
    dtypes=(F32,),
    guard=lambda op, _: _tiled(op.frag.type),
)
def _tile_scale(b: Builder, op: ops.FragScale, site: Site) -> tuple[Value, ...]:
    """Each lane multiplies the elements it holds by the factors of their rows."""
    kind, wide = op.frag.type, element(op.offset.type)
    assert isinstance(kind, VecType), "a lane holds its elements of a sum as a vector"
    places = _places(b, kind, wide)
    lines = (b.mul(b.extract(places, 2 * slot + 1), op.stride) for slot in range(kind.n))
    factors = b.pack([b.load(op.ptr, b.add(op.offset, line)) for line in lines])
    return (b.mul(op.frag, factors),)


@row(
    ops.FragStore,
    "apple.tile_store",
    Apple,
    requires=WHOLE,
    dtypes=(F32, I32),
    guard=lambda op, _: _tiled(op.frag.type),
)
def _tile_store(b: Builder, op: ops.FragStore, site: Site) -> tuple[Value, ...]:
    """Each lane stores the elements it holds that lie within the extents, converted to the type of the pointer."""
    kind, wide, stored = op.frag.type, element(op.offset.type), element(op.ptr.type)
    assert isinstance(kind, VecType), "a lane holds its elements of a sum as a vector"
    places = _places(b, kind, wide)
    values = op.frag if kind.dtype == stored else b.cast(op.frag, VecType(kind.n, stored))
    limits = [convert(b, extent, wide) for extent in op.extents]
    for slot in range(kind.n):
        column, line = (b.extract(places, 2 * slot + axis) for axis in range(2))
        across = column if op.step is None else b.mul(column, op.step)
        index = b.add(b.add(op.offset, b.mul(line, op.stride)), across)
        if not limits:
            b.store(op.ptr, index, b.extract(values, slot))
            continue
        inside = (b.lt(place, limit) for place, limit in zip((line, column), limits, strict=True))
        with b.if_(b.binary(Arith.LAND, *inside)) as branch, branch.then():
            b.store(op.ptr, index, b.extract(values, slot))
    return ()


def _scaled(op: ops.Mma, site: Site) -> bool:
    return op.sa is not None


@row(ops.Mma, "nv.mma_scaled", NV, archs=LDMATRIX_BYTES, requires=UNIT, dtypes=NARROW, guard=_scaled)
def _mma_scaled(b: Builder, op: ops.Mma, site: Site) -> tuple[Value, ...]:
    """The block-scaled `mma.sync` of the A and B registers into the f32 accumulator registers, with the scales of
    each row of A and column of B: the instruction the target names for the operands' types, the type of the scales,
    the depth and the scales a row, which the planned fragments carry (the columns of A and of its scales)."""
    source = site.source
    assert isinstance(source, ops.Mma) and source.sa is not None and op.sa is not None and op.sb is not None
    a, scales = source.a.type, source.sa.type
    assert isinstance(a, FragType) and isinstance(scales, FragType), f"{a} and {scales} are not fragment types"
    lhs, rhs = (Token(str(_frag_dtype(operand))) for operand in (source.a, source.b))
    planned = (FORMATS[scales.dtype], a.cols, scales.cols)
    form = next((f for f in site.target.matrix_scalings(lhs, rhs) if (f.scale, f.depth, f.scales) == planned), None)
    assert form is not None, f"{site.target.arch} has no instruction for {lhs} by {rhs} scaled by {scales.dtype}"
    held = {"instruction": form.text, "code_bits": form.code_bits}
    return (emit(b, "nv.mma_text", op.c.type, op.a, op.b, op.c, op.sa, op.sb, **held),)
