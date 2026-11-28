"""The matrix unit's rows: the fragment ops of the planned stage become `ldmatrix` and `mma.sync` on NVIDIA and the
simdgroup 8x8 blocks on Apple.

The planned stage names a fragment by role and shape and leaves its lane layout open (`FragType`). The legal stage fixes
it: on NVIDIA a lane holds a few 32-bit registers that `ldmatrix` fills and `mma.sync` reads, as plain vectors, and on
Apple a simdgroup holds one opaque 8x8 block. The lane tables are the PTX ISA's, read from `nvvm/mma.py`:
lane `l` of the A fragment reads the row `(l & 7) + 8 * ((l >> 3) & 1)` and the column `8 * (l >> 4)` of the 16x16
block, and holds four f32 of the accumulator at row `l // 4 + 8 * (r >> 1)` and column `2 * (l % 4) + (r & 1)`.
"""

from ....compiler.dtypes import BF16, F16, F32, I32, I64, Dtype
from ....compiler.ir import Op as Arith
from ....facts.targets import NV, Apple, Feature, Target
from .. import ops
from ..builder import Builder
from ..ops import IndexKind
from ..types import FragRole, FragType, Type, VecType, VendorType, element
from ..values import Value
from .nodes import (
    AppleSimdgroupLoad,
    AppleSimdgroupMultiplyAccumulate,
    AppleSimdgroupStore,
    MatrixElement,
    MmaOperand,
    MmaShape,
    NVLdMatrix,
    NVMmaSync,
)
from .shared import convert, emit, emit_void
from .table import Site, row

SM80 = NV[80]
UNIT = (Feature.TENSOR_CORE,)
OPERANDS = (F16, BF16)  # the NVIDIA products the m16n8k16 instruction covers, with f32 accumulators
BLOCKS = (F16, F32)  # the Apple blocks that have a verified load and multiply: bfloat16 keeps the fma fold
APPLE_BLOCK = (8, 8)


def fragment_type(frag: Type, target: Target) -> Type:
    """The legal type of a planned fragment on `target`: the lane's registers as a vector on NVIDIA, one opaque block on
    Apple."""
    assert isinstance(frag, FragType), f"{frag} is not a fragment type"
    if isinstance(target, Apple):
        return VendorType("apple.simdgroup_matrix", frag.dtype, APPLE_BLOCK)
    match frag.role:
        case FragRole.A:
            return VecType(4, I32)
        case FragRole.B:
            return VecType(2, I32)
        case FragRole.C:
            return VecType(4, frag.dtype)


@row(ops.FragZero, "frag.zero", NV, Apple, requires=UNIT)
def _zero(b: Builder, op: ops.FragZero, site: Site) -> tuple[Value, ...] | None:
    """A zero fragment stays a node of the legal stage, with the vector or block type of its target, which the printer
    spells as zero registers."""
    if not isinstance(op.results[0].type, FragType):  # a round before retyped it
        return None
    zero = b.value(fragment_type(op.results[0].type, site.target))
    b.emit(ops.FragZero(results=(zero,)))
    return (zero,)


def _index(b: Builder, offset: Value, stride: Value, row_term: Value, column: Value) -> Value:
    """`offset + row * stride + column`, in the type of `offset`."""
    return b.add(b.add(offset, b.mul(row_term, convert(b, stride, offset.type))), column)


@row(ops.FragLoad, "nv.ldmatrix.a", NV, minimum=SM80, requires=UNIT, variants={"a"}, dtypes=OPERANDS)
def _ldmatrix_a(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 16x16 A block by `ldmatrix.x4`: lane `l` names the 16-byte row `(l & 7) + 8 * ((l >> 3) & 1)` and the half
    `8 * (l >> 4)` of it, and the four registers it gets are the four A registers."""
    lane = b.cast(b.index(IndexKind.LANE_ID), op.offset.type)

    def const(number: int) -> Value:
        return b.const(number, op.offset.type)

    rows = b.add(
        b.binary(Arith.AND, lane, const(7)),
        b.mul(const(8), b.binary(Arith.AND, b.binary(Arith.SHR, lane, const(3)), const(1))),
    )
    columns = b.mul(const(8), b.binary(Arith.SHR, lane, const(4)))
    source = b.ptr_add(op.ptr, _index(b, op.offset, op.stride, rows, columns))
    return (emit(b, NVLdMatrix, VecType(4, I32), 4, False, source),)


@row(ops.FragLoad, "nv.ldmatrix.b", NV, minimum=SM80, requires=UNIT, variants={"b"}, dtypes=OPERANDS)
def _ldmatrix_b(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """The 16x8 B block, a logical [k][n] tile, by `ldmatrix.x2.trans`: lane `l` names the 16-byte row `l & 15`."""
    lane = b.cast(b.index(IndexKind.LANE_ID), op.offset.type)
    rows = b.binary(Arith.AND, lane, b.const(15, op.offset.type))
    source = b.ptr_add(op.ptr, _index(b, op.offset, op.stride, rows, b.const(0, op.offset.type)))
    return (emit(b, NVLdMatrix, VecType(2, I32), 2, True, source),)


@row(ops.Mma, "nv.mma_sync", NV, minimum=SM80, requires=UNIT, dtypes=OPERANDS)
def _mma_sync(b: Builder, op: ops.Mma, site: Site) -> tuple[Value, ...]:
    """`mma.sync.aligned.m16n8k16` of the A and B registers into the f32 accumulator registers."""
    assert site.source is not None and isinstance(site.source, ops.Mma)
    operand = MmaOperand(str(_frag_dtype(site.source.a)))
    return (emit(b, NVMmaSync, op.c.type, MmaShape.M16N8K16, operand, op.a, op.b, op.c),)


def _frag_dtype(frag: Value) -> Dtype:
    assert isinstance(frag.type, FragType), f"{frag.type} is not a fragment type"
    return frag.type.dtype


@row(ops.FragStore, "nv.mma_store_c", NV, minimum=SM80, requires=UNIT, dtypes=(F32,))
def _store_c(b: Builder, op: ops.FragStore, site: Site) -> tuple[Value, ...]:
    """The accumulator's four f32 registers of a lane stored at their elements: register `r` is the row
    `l // 4 + 8 * (r >> 1)` and the column `2 * (l % 4) + (r & 1)` of the 16x8 block."""
    lane = b.cast(b.index(IndexKind.LANE_ID), op.offset.type)

    def const(number: int) -> Value:
        return b.const(number, op.offset.type)

    group = b.binary(Arith.SHR, lane, const(2))
    column = b.mul(const(2), b.binary(Arith.AND, lane, const(3)))
    for register in range(4):
        rows = b.add(group, const(8 * (register >> 1)))
        index = _index(b, op.offset, op.stride, rows, b.add(column, const(register & 1)))
        b.store(op.ptr, index, b.extract(op.frag, register))
    return ()


@row(ops.FragLoad, "apple.simdgroup_load", Apple, requires=UNIT, variants={"a", "b"}, dtypes=BLOCKS)
def _simdgroup_load(b: Builder, op: ops.FragLoad, site: Site) -> tuple[Value, ...]:
    """An 8x8 block read where the pointer points, shared or global: Apple loads fragments straight from device memory
    with no shared tile, which the matrix pass chooses by the space of the pointer it gives."""
    block = fragment_type(op.results[0].type, site.target)
    source = b.ptr_add(op.ptr, op.offset)
    return (
        emit(b, AppleSimdgroupLoad, block, MatrixElement(str(_pointee(op.ptr))), source, convert(b, op.stride, I64)),
    )


def _pointee(pointer: Value) -> Dtype:
    return element(pointer.type)


@row(ops.Mma, "apple.simdgroup_multiply_accumulate", Apple, requires=UNIT, dtypes=BLOCKS)
def _simdgroup_mul_acc(b: Builder, op: ops.Mma, site: Site) -> tuple[Value, ...]:
    return (emit(b, AppleSimdgroupMultiplyAccumulate, op.c.type, op.a, op.b, op.c),)


@row(ops.FragStore, "apple.simdgroup_store", Apple, requires=UNIT, dtypes=(F32,))
def _simdgroup_store(b: Builder, op: ops.FragStore, site: Site) -> tuple[Value, ...]:
    emit_void(b, AppleSimdgroupStore, op.frag, b.ptr_add(op.ptr, op.offset), convert(b, op.stride, I64))
    return ()
