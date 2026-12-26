from collections.abc import Callable, Iterator, Mapping

from ....compiler.dtypes import BF16, F16, F32, I32, I64, U1, U16, U32, U64, fp
from ....compiler.narrow import native
from ....errors import TargetError
from ....facts.catalog import TMEM_WIDTHS
from ....facts.targets import AMD, NV, Apple, Feature, Target
from ....facts.targets import Dtype as Token
from ....quantization import E4M3FN, E8M0
from .. import ops
from ..builder import Builder
from ..context import Refusal
from ..llvm.amdgpu import AMDGPU
from ..llvm.dialect import AIR, NVVM, Dialect
from ..ops import CastKind, CombineOp, ShuffleMode, VendorOp
from ..types import VecType, element, is_shared
from ..values import Value
from .matrix import ANY_COLUMNS, tile_columns, tile_type
from .nodes import (
    AppleSimdBallot,
    AppleSimdgroupBarrier,
    AppleSimdgroupLoad,
    AppleSimdgroupMultiplyAccumulate,
    AppleSimdgroupStore,
    AppleSimdPrefixExclusiveSum,
    AppleSimdSum,
    AppleTile,
    AppleTileMultiplyAccumulate,
    AppleTilePlaces,
    AppleTileRows,
    MatrixElement,
    MmaOperand,
    MmaShape,
    NarrowFormat,
    NVBulkLoad,
    NVClusterRank,
    NVClusterSync,
    NVCpAsync,
    NVCpAsyncCommit,
    NVCpAsyncWait,
    NVCpAsyncWaitAll,
    NVCvtFromNarrow,
    NVCvtToNarrow,
    NVDsmemLoad,
    NVLdMatrix,
    NVMbarrierArrive,
    NVMbarrierArriveExpectTx,
    NVMbarrierInit,
    NVMbarrierWait,
    NVMmaHalf,
    NVMmaScaled,
    NVMmaSync,
    NVMovMatrix,
    NVRedux,
    NVReduxSync,
    NVShflSync,
    NVShuffle,
    NVTmemAlloc,
    NVTmemCommit,
    NVTmemDealloc,
    NVTmemDescriptor,
    NVTmemFence,
    NVTmemLoad,
    NVTmemMma,
    NVTmemMmaScaled,
    NVTmemReduce,
    NVTmemRelinquish,
    NVTmemStore,
    NVVote,
    NVVoteSync,
    VendorFast,
)
from .shared import convert, emit, emit_void, flag
from .table import Site, row

type Build = Callable[[Builder, ops.Intrinsic, Site], tuple[Value, ...]]

SM80 = NV[80]
TMEM_COLUMNS = (32, 64, 128, 256, 512)
TMEM_SCALES = (1, 2, 4)
APPLE_ROWS = 16
CVT = {
    "e4m3": (NarrowFormat.E4M3FN, fp(4, 3)),
    "e5m2": (NarrowFormat.E5M2, fp(5, 2)),
    "e2m3": (NarrowFormat.E2M3, fp(2, 3)),
    "e3m2": (NarrowFormat.E3M2, fp(3, 2)),
    "e2m1": (NarrowFormat.E2M1, fp(2, 1)),
}
VENDORS = {"apple": "an Apple GPU", "nv": "an NVIDIA GPU"}


def _function(op: ops.Intrinsic) -> str:
    return op.name.partition(".")[2]


def _constant(op: ops.Intrinsic, site: Site, argument: Value, what: str) -> int | float | bool | str:
    """The value of an argument that the node holds as an attribute: a pinned call must pass a constant for it."""
    if argument not in site.consts:
        raise Refusal(
            op.name, f"its {what} must be a constant, since the instruction takes it as part of its opcode", op.span
        )
    return site.consts[argument]


def _need(op: ops.Intrinsic, site: Site, ok: bool, reason: str, instead: str) -> None:
    """The refusal of an instruction the target's generation lacks: it names the public function, the target, why and
    the way out."""
    if not ok:
        raise TargetError(f"krn.lang.nv.{_function(op)}", site.target.arch, reason, instead, span=op.span)


def _node(node: type[VendorOp]) -> Build:
    """A pinned call that is one node over its arguments, of its result's type."""

    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        return (emit(b, node, op.results[0].type, *op.args),)

    return build


def _fast(function: str) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        return (emit(b, VendorFast, op.results[0].type, function, op.args),)

    return build


def _approximate(dialect: type[Dialect]) -> dict[str, Build]:
    """The approximate functions of a vendor, one for each form its dialect spells."""
    return {f"fast_{function}": _fast(function) for function in dialect.fast_forms}


def _shuffle(mode: ShuffleMode) -> Build:
    """Apple's shuffle is the planned shuffle of its mode, which the Apple row spells as `simd_shuffle` by words."""

    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        x, lane = op.args
        return (b.shuffle(mode, x, lane),)

    return build


def _ballot(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    return (emit(b, AppleSimdBallot, U64, flag(b, op.args[0])),)


def _barrier(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    emit_void(b, AppleSimdgroupBarrier)
    return ()


def _load(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    source, stride = op.args
    elem = MatrixElement(str(element(source.type)))
    return (emit(b, AppleSimdgroupLoad, op.results[0].type, elem, source, convert(b, stride, I64)),)


def _store(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    block, destination, stride = op.args
    emit_void(b, AppleSimdgroupStore, block, destination, convert(b, stride, I64))
    return ()


def _filled(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A block of zeros is a zero fragment. Metal fills with any value, and no node spells a fill of another yet."""
    if _constant(op, site, op.args[0], "value") != 0:
        raise Refusal(op.name, "a block filled with a value other than zero has no node yet", op.span)
    block = b.value(op.results[0].type)
    b.emit(ops.FragZero(results=(block,)))
    return (block,)


def _sizes(op: ops.Intrinsic, site: Site) -> tuple[int, int]:
    """The constants `n` and `k` that end a call of `matmul2d`: the columns of its sum and the depth it adds over."""
    columns, depth = (int(_constant(op, site, value, name)) for value, name in zip(op.args[-2:], "nk", strict=True))
    return columns, depth


def _tile(b: Builder, op: ops.Intrinsic, first: Value, sizes: tuple[Value, ...], columns: int) -> Value:
    """The tile whose first element `first` points at, where it lies: `sizes` are its stride, rows and columns, and
    `columns` the ones every such tile has."""
    dtype = element(first.type)
    if dtype not in (F16, BF16, F32):
        raise Refusal(op.name, f"it multiplies tiles of f16, bf16 or f32, not of {dtype}", op.span)
    extents = (convert(b, each, I32) for each in sizes)
    return emit(b, AppleTile, tile_type(dtype, columns), MatrixElement(str(dtype)), first, *extents)


def _matmul(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    first, second, across, down, high, wide, _, _ = op.args
    columns, depth = _sizes(op, site)
    left = _tile(b, op, first, (across, high, b.const(depth, I32)), depth)
    right = _tile(b, op, second, (down, wide, b.const(depth, I32)), depth)
    kinds = (MatrixElement(str(element(each.type))) for each in (first, second))
    held = (False, True, is_shared(first.type), is_shared(second.type), depth, depth, left, right)
    kind = op.results[0].type
    return (emit(b, AppleTileMultiplyAccumulate, kind, *kinds, APPLE_ROWS, columns, depth, *held),)


def _matmul_add(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    *registers, first, stride, high, wide, _, _ = op.args
    columns, depth = _sizes(op, site)
    held, factor = registers[: columns // 2], registers[columns // 2 :]
    if len(factor) != depth // 2 or {element(each.type) for each in factor} != {element(first.type)}:
        need = f"`a` is the {depth // 2} registers a lane holds of 16 rows of {depth} elements of b's type"
        raise Refusal(op.name, f"{need}, and `c` the {columns // 2} it holds of 16 rows of {columns}", op.span)
    right = _tile(b, op, first, (stride, high, wide), int(site.consts.get(wide, ANY_COLUMNS)))
    kinds = (MatrixElement(str(element(first.type))),) * 2
    shared = is_shared(first.type), ANY_COLUMNS, tile_columns(right)
    values = (False, False, False, *shared, b.pack(factor), right, b.pack(held))
    kind = op.results[0].type
    return (emit(b, AppleTileMultiplyAccumulate, kind, *kinds, APPLE_ROWS, columns, depth, *values),)


def _matmul_place(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    columns, depth = _sizes(op, site)
    like, given, _, _ = op.args
    slot, kind = int(_constant(op, site, given, "slot")), MatrixElement(str(element(like.type)))
    places = emit(b, AppleTilePlaces, VecType(columns, I32), kind, APPLE_ROWS, columns, depth)
    return (b.pack([convert(b, b.extract(places, 2 * slot + axis), U32) for axis in (1, 0)]),)


def _matmul_rows(reduction: CombineOp) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        *held, like, _, _ = op.args
        shape = MatrixElement(str(element(like.type))), APPLE_ROWS, *_sizes(op, site)
        return (emit(b, AppleTileRows, op.results[0].type, reduction, *shape, b.pack(held)),)

    return build


APPLE: Mapping[str, Build] = {
    "matmul2d_m16": _matmul,
    "matmul2d_m16_add": _matmul_add,
    "matmul2d_m16_max_rows": _matmul_rows(CombineOp.MAX),
    "matmul2d_m16_place": _matmul_place,
    "matmul2d_m16_sum_rows": _matmul_rows(CombineOp.ADD),
    "simd_shuffle": _shuffle(ShuffleMode.IDX),
    "simd_shuffle_up": _shuffle(ShuffleMode.UP),
    "simd_shuffle_down": _shuffle(ShuffleMode.DOWN),
    "simd_shuffle_xor": _shuffle(ShuffleMode.XOR),
    "simd_ballot": _ballot,
    "simd_sum": _node(AppleSimdSum),
    "simd_prefix_exclusive_sum": _node(AppleSimdPrefixExclusiveSum),
    "simdgroup_barrier": _barrier,
    "make_filled_simdgroup_matrix": _filled,
    "simdgroup_load": _load,
    "simdgroup_multiply_accumulate": _node(AppleSimdgroupMultiplyAccumulate),
    "simdgroup_store": _store,
    **_approximate(AIR),
}


def _shfl(mode: NVShuffle) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        mask, x, lane, clamp = (convert(b, argument, I32) for argument in op.args)
        return (convert(b, emit(b, NVShflSync, I32, mode, mask, x, lane, clamp), op.results[0].type),)

    return build


def _vote(mode: NVVote) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        mask, pred = op.args
        voted = emit(b, NVVoteSync, U32 if mode is NVVote.BALLOT else U1, mode, convert(b, mask, I32), flag(b, pred))
        return (convert(b, voted, op.results[0].type),)

    return build


def _redux(instruction: NVRedux) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        _need(op, site, SM80.matches(site.target), "redux.sync is an sm_80 instruction", "use the shuffle butterfly")
        x, mask = op.args
        return (emit(b, NVReduxSync, op.results[0].type, instruction, x, convert(b, mask, I32)),)

    return build


def _movmatrix(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _need(op, site, NV[75].matches(site.target), "movmatrix needs sm_75 or later", "transpose by lane shuffles")
    return (emit(b, NVMovMatrix, U32, op.args[0]),)


def _ldmatrix(count: int) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        _need(
            op,
            site,
            SM80.matches(site.target),
            "ldmatrix is read here as an sm_80 matrix path",
            "load the tile by lanes",
        )
        source, trans = op.args
        transposed = bool(_constant(op, site, trans, "trans"))
        return (emit(b, NVLdMatrix, op.results[0].type, count, transposed, source),)

    return build


def _mma_words(b: Builder, op: ops.Intrinsic, site: Site) -> Iterator[Value]:
    """The A, B and C vectors of a register `mma.sync` of 16 of k, packed from the call's operands, a lane's registers
    one by one."""
    _need(op, site, SM80.matches(site.target), "mma.sync.m16n8k16 is an sm_80 instruction", "multiply with `@`")
    return (b.pack(registers) for registers in (op.args[:4], op.args[4:6], op.args[6:]))


def _mma(operand: MmaOperand) -> Build:
    """The register `mma.sync` of 16 of k over half-type words into f32 accumulators."""

    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        words = _mma_words(b, op, site)
        return (emit(b, NVMmaSync, op.results[0].type, MmaShape.M16N8K16, operand, *words),)

    return build


def _mma_half(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """The register `mma.sync` of 16 of k over f16 words into f16 accumulators."""
    return (emit(b, NVMmaHalf, op.results[0].type, *_mma_words(b, op, site)),)


def _unbuilt(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A declared `mma.sync` whose lowering from a lane's registers is not built, refused by name."""
    raise TargetError(
        f"krn.lang.nv.{_function(op)}",
        site.target.arch,
        "the lowering of this instruction from a lane's registers is not built",
        "multiply tiles with `@`, which the target lowers to its matrix instructions",
        span=op.span,
    )


def _mma_block_scaled(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """Lower a register product only when the target consumes the exact packed layout."""
    name = _function(op)
    scale, run = (E4M3FN, 16) if name == "mma_sync_m16n8k64_mxf4nvf4" else (E8M0, 32)
    if name == "mma_sync_m16n8k32_mxf8":
        code, depth = Token.F8E4M3FN, 32
    else:
        code, depth = Token.F4E2M1, 64
    form = site.target.matrix_scaled(code, code, scale, run)
    if form is None or form.depth != depth or form.tensor_memory:
        raise TargetError(
            f"krn.lang.nv.{name}",
            site.target.arch,
            f"no packed {depth}-wide {code.name} warp product with one scale per {run} codes",
            "run on sm_120a or use a.scaled(sa) @ w.scaled(sw).transpose() on a target with block scaling",
            span=op.span,
        )
    a, w, c, scales = op.args[:4], op.args[4:6], op.args[6:10], op.args[10:]
    vectors = (b.pack(registers) for registers in (a, w, c))
    return (emit(b, NVMmaScaled, op.results[0].type, form.text, form.code_bits, *vectors, *scales),)


def _cp_async(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _need(
        op,
        site,
        Feature.ASYNC_COPY in site.target.features,
        "it has no asynchronous copy",
        "copy with a load and a store",
    )
    destination, source, nbytes, src_bytes = op.args
    count = int(_constant(op, site, nbytes, "nbytes"))
    emit_void(b, NVCpAsync, count, destination, source, convert(b, src_bytes, I32))
    return ()


def _commit(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    emit_void(b, NVCpAsyncCommit)
    return ()


def _wait(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    groups = int(_constant(op, site, op.args[0], "pending groups"))
    emit_void(b, NVCpAsyncWait, b.const(groups, I32))
    return ()


def _wait_all(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    emit_void(b, NVCpAsyncWaitAll)
    return ()


def _clusters(op: ops.Intrinsic, site: Site) -> None:
    _need(op, site, Feature.CLUSTERS in site.target.features, "it launches no clusters", "launch plain blocks")


def _mbarrier_init(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    bar, count = op.args
    emit_void(b, NVMbarrierInit, bar, convert(b, count, I32))
    return ()


def _mbarrier_arrive(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    return (emit(b, NVMbarrierArrive, op.results[0].type, *op.args),)


def _mbarrier_arrive_expect_tx(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    bar, nbytes = op.args
    return (emit(b, NVMbarrierArriveExpectTx, op.results[0].type, bar, convert(b, nbytes, I32)),)


def _mbarrier_wait(parity: bool) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        bar, phase = op.args
        emit_void(b, NVMbarrierWait, parity, bar, convert(b, phase, I32) if parity else phase)
        return ()

    return build


def _bulk_copy(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    destination, source, nbytes, bar = op.args
    emit_void(b, NVBulkLoad, destination, bar, source, convert(b, nbytes, I32))
    return ()


def _cluster_sync(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _clusters(op, site)
    emit_void(b, NVClusterSync)
    return ()


def _cluster_rank(count: bool) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        _clusters(op, site)
        return (convert(b, emit(b, NVClusterRank, I32, count), op.results[0].type),)

    return build


def _dsmem_load(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _clusters(op, site)
    pointer, rank = op.args
    return (emit(b, NVDsmemLoad, op.results[0].type, pointer, convert(b, rank, I32)),)


def _tensor_memory(op: ops.Intrinsic, site: Site) -> None:
    _need(
        op,
        site,
        Feature.TENSOR_MEMORY in site.target.features,
        "it has no tensor memory or tcgen05 matrix instructions, which sm_100a and sm_110a have",
        "multiply with mma.sync or `@`, or run on a target with TENSOR_MEMORY",
    )


def _tmem_columns(op: ops.Intrinsic, site: Site, columns: Value) -> int:
    count = int(_constant(op, site, columns, "columns"))
    _need(
        op,
        site,
        count in TMEM_COLUMNS,
        f"tensor memory comes in a power of two of 32 columns up to 512, not {count}",
        "ask for 32, 64, 128, 256 or 512 columns",
    )
    return count


def _tmem_alloc(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    slot, columns = op.args
    emit_void(b, NVTmemAlloc, _tmem_columns(op, site, columns), slot)
    return ()


def _tmem_dealloc(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    taddr, columns = op.args
    emit_void(b, NVTmemDealloc, _tmem_columns(op, site, columns), taddr)
    return ()


def _tmem_relinquish(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    emit_void(b, NVTmemRelinquish)
    return ()


def _tmem_descriptor(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    tile, leading, stride = op.args
    offsets = (int(_constant(op, site, leading, "leading")), int(_constant(op, site, stride, "stride")))
    _need(
        op,
        site,
        all(offset % 16 == 0 and 0 < offset < 1 << 18 for offset in offsets),
        f"the descriptor takes byte offsets that are multiples of 16 below 256 KiB, not {offsets}",
        "lay the core matrices of 8 rows by 16 bytes at such offsets",
    )
    return (emit(b, NVTmemDescriptor, op.results[0].type, *offsets, tile),)


def _tmem_mma(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    d, lhs, rhs, idesc, accumulate = op.args
    emit_void(b, NVTmemMma, d, lhs, rhs, idesc, b.cast(accumulate, U32, CastKind.CONVERT))
    return ()


def _tmem_mma_scaled(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    *operands, accumulate, scales = op.args
    count = int(_constant(op, site, scales, "scales"))
    _need(
        op,
        site,
        count in TMEM_SCALES,
        f"a block-scaled tcgen05 multiply has 1, 2 or 4 scales a row, not {count}",
        "pass 1 for `kind::mxf8f6f4`, 2 for `kind::mxf4` or 4 for `kind::mxf4nvf4`",
    )
    emit_void(b, NVTmemMmaScaled, count, *operands, b.cast(accumulate, U32, CastKind.CONVERT))
    return ()


def _tmem_store(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    emit_void(b, NVTmemStore, *op.args)
    return ()


def _tmem_commit(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    emit_void(b, NVTmemCommit, *op.args)
    return ()


def _tmem_load(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    _tensor_memory(op, site)
    if len(op.args) == 1:
        return (b.cast(emit(b, NVTmemLoad, U32, 1, *op.args), F32, CastKind.BITCAST),)
    address, width = op.args
    columns = int(_constant(op, site, width, "columns"))
    _need(op, site, columns in TMEM_WIDTHS, f"cannot load {columns} columns", "use a power of two from 2 to 128")
    return (emit(b, NVTmemLoad, op.results[0].type, columns, address),)


def _tmem_reduce(*, maximum: bool, keep: bool = False) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        _need(
            op,
            site,
            Feature.TENSOR_MEMORY_REDUCTION in site.target.features,
            "it lacks TENSOR_MEMORY_REDUCTION for tcgen05.ld.red",
            "reduce register values or use sm_103a or sm_110a",
        )
        address, width = op.args
        columns = int(_constant(op, site, width, "columns"))
        _need(
            op,
            site,
            columns in TMEM_WIDTHS,
            f"tcgen05.ld.red cannot reduce {columns} columns",
            "use a power of two from 2 to 128",
        )
        if keep:
            return (emit(b, NVTmemReduce, op.results[0].type, maximum, True, columns, address),)
        word = emit(b, NVTmemReduce, U32, maximum, False, columns, address)
        return (b.cast(word, F32, CastKind.BITCAST),)

    return build


def _tmem_fence(*, before: bool) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        _tensor_memory(op, site)
        emit_void(b, NVTmemFence, before)
        return ()

    return build


def _encode(name: str) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        form, dtype = CVT[name]
        _need(op, site, native(site.target, dtype), f"it has no {name} conversion instruction", "convert by software")
        hi, lo = op.args
        return (emit(b, NVCvtToNarrow, U16, form, hi, lo),)

    return build


def _decode(name: str) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        form, dtype = CVT[name]
        _need(op, site, native(site.target, dtype), f"it has no {name} conversion instruction", "convert by software")
        return (emit(b, NVCvtFromNarrow, U32, form, op.args[0]),)

    return build


NV_BUILDS: Mapping[str, Build] = {
    **{f"shfl_sync_{mode}": _shfl(mode) for mode in NVShuffle},
    **{f"vote_sync_{mode}": _vote(mode) for mode in NVVote},
    **{f"redux_sync_{instruction}": _redux(instruction) for instruction in NVRedux},
    "movmatrix": _movmatrix,
    "ldmatrix_x2": _ldmatrix(2),
    "ldmatrix_x4": _ldmatrix(4),
    "mma_sync_m16n8k16_f16": _mma(MmaOperand.F16),
    "mma_sync_m16n8k16_bf16": _mma(MmaOperand.BF16),
    "mma_sync_m16n8k16_f16_f16": _mma_half,
    "mma_sync_m16n8k32_s8": _unbuilt,
    "mma_sync_m16n8k32_mxf8": _mma_block_scaled,
    "mma_sync_m16n8k64_mxf4": _mma_block_scaled,
    "mma_sync_m16n8k64_mxf4nvf4": _mma_block_scaled,
    "mma_sync_m8n8k4_f64": _unbuilt,
    "cp_async": _cp_async,
    "cp_async_commit_group": _commit,
    "cp_async_wait_group": _wait,
    "cp_async_wait_all": _wait_all,
    "mbarrier_init": _mbarrier_init,
    "mbarrier_arrive": _mbarrier_arrive,
    "mbarrier_arrive_expect_tx": _mbarrier_arrive_expect_tx,
    "mbarrier_wait": _mbarrier_wait(parity=False),
    "mbarrier_wait_parity": _mbarrier_wait(parity=True),
    "bulk_copy": _bulk_copy,
    "cluster_sync": _cluster_sync,
    "cluster_block_rank": _cluster_rank(count=False),
    "cluster_num_blocks": _cluster_rank(count=True),
    "dsmem_load": _dsmem_load,
    "tcgen05_alloc": _tmem_alloc,
    "tcgen05_relinquish": _tmem_relinquish,
    "tcgen05_dealloc": _tmem_dealloc,
    "tcgen05_descriptor": _tmem_descriptor,
    "tcgen05_mma": _tmem_mma,
    "tcgen05_mma_scaled": _tmem_mma_scaled,
    "tcgen05_store": _tmem_store,
    "tcgen05_commit": _tmem_commit,
    "tcgen05_load": _tmem_load,
    "tcgen05_load_columns": _tmem_load,
    "tcgen05_reduce_min": _tmem_reduce(maximum=False),
    "tcgen05_load_min": _tmem_reduce(maximum=False, keep=True),
    "tcgen05_reduce_max": _tmem_reduce(maximum=True),
    "tcgen05_load_max": _tmem_reduce(maximum=True, keep=True),
    "tcgen05_fence_before": _tmem_fence(before=True),
    "tcgen05_fence_after": _tmem_fence(before=False),
    **_approximate(NVVM),
    **{f"cvt_rn_satfinite_{name}x2_f32": _encode(name) for name in CVT},
    **{f"cvt_rn_f16x2_{name}x2": _decode(name) for name in CVT},
}


AMD_BUILDS: Mapping[str, Build] = _approximate(AMDGPU)


def _build(builds: Mapping[str, Build], op: ops.Intrinsic) -> Build:
    """The builder of a pinned call's function, or the refusal that this compiler has no such function in its module."""
    if (build := builds.get(_function(op))) is None:
        raise Refusal(op.name, f"krn.lang.{op.name.partition('.')[0]} has no function {_function(op)}", op.span)
    return build


@row(ops.Intrinsic, "pinned.amd", AMD, variants={"amd"}, note="an approximate function of krn.math")
def _amd(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    return _build(AMD_BUILDS, op)(b, op, site)


@row(ops.Intrinsic, "pinned.apple", Apple, variants={"apple"}, note="a call of krn.lang.apple")
def _apple(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    return _build(APPLE, op)(b, op, site)


@row(ops.Intrinsic, "pinned.nv", NV, variants={"nv"}, note="a call of krn.lang.nv")
def _nv(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    return _build(NV_BUILDS, op)(b, op, site)


@row(ops.Intrinsic, "pinned.elsewhere.apple", Target, variants={"apple"})
@row(ops.Intrinsic, "pinned.elsewhere.nv", Target, variants={"nv"})
def _elsewhere(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A vendor's instruction on a target of another vendor: refused by name, with the vendor that runs it."""
    vendor = op.name.partition(".")[0]
    raise TargetError(
        f"krn.lang.{vendor}.{_function(op)}",
        site.target.arch,
        f"it is an instruction of {VENDORS[vendor]}, and this target has no form of it",
        f"run on {VENDORS[vendor]}, or call the portable function that the compiler maps to the same instruction there",
        span=op.span,
    )
