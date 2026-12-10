from collections.abc import Callable, Mapping

from ....compiler.dtypes import F32, I32, I64, U1, U16, U32, U64, fp
from ....compiler.narrow import FORMATS, native
from ....errors import TargetError
from ....facts.targets import NV, Apple, Feature, Target
from ....facts.targets import Dtype as Token
from .. import ops
from ..builder import Builder
from ..context import Refusal
from ..ops import CastKind, ShuffleMode, VendorOp
from ..types import VecType, element
from ..values import Value
from .nodes import (
    AppleFast,
    AppleSimdBallot,
    AppleSimdgroupBarrier,
    AppleSimdgroupLoad,
    AppleSimdgroupMultiplyAccumulate,
    AppleSimdgroupStore,
    AppleSimdPrefixExclusiveSum,
    AppleSimdSum,
    MatrixElement,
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
    NVFast,
    NVLdMatrix,
    NVMbarrierArrive,
    NVMbarrierArriveExpectTx,
    NVMbarrierInit,
    NVMbarrierWait,
    NVMmaScaled,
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
    NVTmemRelinquish,
    NVTmemStore,
    NVVote,
    NVVoteSync,
)
from .shared import FAST_NAMES, convert, emit, emit_void, flag
from .table import Site, row

type Build = Callable[[Builder, ops.Intrinsic, Site], tuple[Value, ...]]

SM80 = NV[80]
TMEM_COLUMNS = (32, 64, 128, 256, 512)
APPLE_FAST = ("exp", "exp2", "log2", "sin", "cos", "rsqrt")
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


def _fast(node: type[VendorOp], function: str) -> Build:
    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        return (emit(b, node, op.results[0].type, function, op.args),)

    return build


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


APPLE: Mapping[str, Build] = {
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
    **{f"fast_{function}": _fast(AppleFast, function) for function in APPLE_FAST},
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
        return (emit(b, NVLdMatrix, VecType(count, I32), count, transposed, source),)

    return build


def _unbuilt(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A declared `mma.sync` whose lowering from a lane's registers is not built, refused by name."""
    raise TargetError(
        f"krn.lang.nv.{_function(op)}",
        site.target.arch,
        "the lowering of this instruction from a lane's registers is not built",
        "multiply tiles with `@`, which the target lowers to its matrix instructions",
        span=op.span,
    )


def _mma_nvfp4(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """NVFP4's block-scaled `mma.sync`, the instruction the target names for e2m1 by e2m1 with an e4m3 scale for each
    16 of k: the call's operands are the lane's registers one by one, packed here into its A, B and C vectors."""
    arch = site.target.arch
    form = site.target.matrix_scaled(Token.F4E2M1, Token.F4E2M1, FORMATS[fp(4, 3)], 16)
    if form is None or form.depth != 64:
        raise TargetError(
            f"krn.lang.nv.{_function(op)}",
            arch,
            f"the matrix unit of {arch} has no block-scaled instruction of 64 of k for e2m1 by e2m1 with an e4m3 scale "
            "for each 16 of k",
            "run it on a card with `kind::mxf4nvf4` (sm_120a), or multiply `a.scaled(sa) @ w.scaled(sw).transpose()`",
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
    emit_void(b, NVCpAsyncWait, convert(b, op.args[0], I32))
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
    *operands, accumulate = op.args
    emit_void(b, NVTmemMmaScaled, *operands, b.cast(accumulate, U32, CastKind.CONVERT))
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
    return (b.cast(emit(b, NVTmemLoad, U32, *op.args), F32, CastKind.BITCAST),)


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
    "ldmatrix_x2": _ldmatrix(2),
    "ldmatrix_x4": _ldmatrix(4),
    "mma_sync_m16n8k16_f16": _unbuilt,
    "mma_sync_m16n8k16_bf16": _unbuilt,
    "mma_sync_m16n8k32_s8": _unbuilt,
    "mma_sync_m16n8k64_mxf4nvf4": _mma_nvfp4,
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
    "tcgen05_fence_before": _tmem_fence(before=True),
    "tcgen05_fence_after": _tmem_fence(before=False),
    **{f"fast_{function}": _fast(NVFast, function) for function in sorted(FAST_NAMES)},
    **{f"cvt_rn_satfinite_{name}x2_f32": _encode(name) for name in CVT},
    **{f"cvt_rn_f16x2_{name}x2": _decode(name) for name in CVT},
}


def _build(builds: Mapping[str, Build], op: ops.Intrinsic) -> Build:
    """The builder of a pinned call's function, or the refusal that this compiler has no such function in its module."""
    if (build := builds.get(_function(op))) is None:
        raise Refusal(op.name, f"krn.lang.{op.name.partition('.')[0]} has no function {_function(op)}", op.span)
    return build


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
