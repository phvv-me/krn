from enum import StrEnum, auto
from typing import ClassVar

from ...dataclass import node
from ..ops import CombineOp, ShuffleMode, VendorOp
from ..values import Value


class NVShuffle(StrEnum):
    IDX = auto()
    UP = auto()
    DOWN = auto()
    BFLY = auto()


class NVVote(StrEnum):
    BALLOT = auto()
    ALL = auto()
    ANY = auto()
    UNI = auto()


class NVRedux(StrEnum):
    ADD = auto()
    MIN = auto()
    MAX = auto()
    UMIN = auto()
    UMAX = auto()
    AND = auto()
    OR = auto()
    XOR = auto()

    @classmethod
    def of(cls, op: CombineOp, *, unsigned: bool) -> NVRedux:
        """The instruction's op: an unsigned minimum or maximum is its own."""
        name = op.value
        return cls(f"u{name}" if unsigned and name in ("min", "max") else name)


class BarrierCountOp(StrEnum):
    POPC = auto()
    AND = auto()
    OR = auto()


class MmaShape(StrEnum):
    M16N8K16 = auto()
    M16N8K32 = auto()
    M8N8K4 = auto()


class MmaOperand(StrEnum):
    F16 = auto()
    BF16 = auto()
    S8 = auto()
    F64 = auto()
    F8E4M3FN = auto()
    F8E5M2 = auto()
    F6E3M2 = auto()
    F6E2M3 = auto()
    F4E2M1 = auto()


class NarrowFormat(StrEnum):
    E4M3FN = auto()
    E5M2 = auto()
    E2M3 = auto()
    E3M2 = auto()
    E2M1 = auto()


class Rounding(StrEnum):
    RM = auto()
    RP = auto()
    RZ = auto()


class RoundedOp(StrEnum):
    ADD = auto()
    MUL = auto()
    DIV = auto()
    FMA = auto()
    SQRT = auto()
    RCP = auto()


class MatrixElement(StrEnum):
    F16 = auto()
    BF16 = auto()
    F32 = auto()
    I8 = auto()


@node
class NVShflSync(VendorOp):
    """`shfl.sync`: lane `lane` of the lanes in `mask` reads the 32-bit word `x` of another lane, as `mode` and `clamp`
    (CUDA's encoding of the segment) say."""

    mnemonic: ClassVar[str] = "nv.shfl_sync"

    mode: NVShuffle
    mask: Value
    x: Value
    lane: Value
    clamp: Value


@node
class NVMatchAny(VendorOp):
    """Return the participating lanes with identical 32-bit words."""

    mnemonic: ClassVar[str] = "nv.match_any"

    mask: Value
    x: Value


@node
class NVVoteSync(VendorOp):
    """`vote.sync`: `ballot` is the i32 mask of the lanes of `mask` whose flag is set, and the others are an i1."""

    mnemonic: ClassVar[str] = "nv.vote_sync"

    mode: NVVote
    mask: Value
    pred: Value


@node
class NVReduxSync(VendorOp):
    """`redux.sync` (sm_80): the 32-bit integer `x` combined over the lanes of `mask`, in each of them."""

    mnemonic: ClassVar[str] = "nv.redux_sync"

    op: NVRedux
    x: Value
    mask: Value


@node
class NVActiveMask(VendorOp):
    """The lanes executing this instruction now, as an i32."""

    mnemonic: ClassVar[str] = "nv.activemask"


@node
class NVBarWarpSync(VendorOp):
    """`bar.warp.sync`: waits for the lanes of `mask`."""

    mnemonic: ClassVar[str] = "nv.bar_warp_sync"

    mask: Value


@node
class NVBarrierCount(VendorOp):
    """`barrier0.popc`, `.and` and `.or`: a block barrier that returns the count, the conjunction or the disjunction of
    the i32 flags of its threads."""

    mnemonic: ClassVar[str] = "nv.barrier_count"
    block_uniform: ClassVar[bool] = True

    op: BarrierCountOp
    flag: Value


@node
class NVMovMatrix(VendorOp):
    """Transpose an 8x8 tile in warp registers."""

    mnemonic: ClassVar[str] = "nv.movmatrix"

    word: Value


@node
class NVLdMatrix(VendorOp):
    """`ldmatrix`: `count` 8x8 b16 blocks from the shared pointer `src` (the block's first element) as `count` words."""

    mnemonic: ClassVar[str] = "nv.ldmatrix"

    count: int
    trans: bool
    src: Value


@node
class NVLdMatrixBytes(VendorOp):
    """`ldmatrix.m16n16.trans.b8` (sm_120a): `count` 16 by 16 blocks of bytes at the shared pointer `src`, each row
    named by a lane, read transposed as `2 * count` words."""

    mnemonic: ClassVar[str] = "nv.ldmatrix_bytes"

    count: int
    src: Value


@node
class NVMmaHalf(VendorOp):
    """`mma.sync.aligned.m16n8k16` of f16 words into f16 accumulators: `a @ b + c` of one warp, `c` two words a lane."""

    mnemonic: ClassVar[str] = "nv.mma_half"

    a: Value
    b: Value
    c: Value


@node
class NVMmaSync(VendorOp):
    """`mma.sync.aligned`: `a @ b + c` of one warp, over the registers `a`, `b` and `c` hold. `ab` is the operand
    type of the product and `shape` its block. `instruction` is the PTX of a form no LLVM intrinsic names (the narrow
    floats), which the printer writes as it stands."""

    mnemonic: ClassVar[str] = "nv.mma_sync"

    shape: MmaShape
    ab: MmaOperand
    a: Value
    b: Value
    c: Value
    instruction: str = ""


@node
class NVMmaScaled(VendorOp):
    """`mma.sync.aligned ... block_scale`: `(a * sa) @ (b * sb) + c` of one warp. `sa` and `sb` are the 32-bit scale
    registers of the lane (byte 0 the scale of the first run of k), `instruction` the PTX up to its operands and
    `code_bits` the bits a code takes in the registers of `a` and `b`."""

    mnemonic: ClassVar[str] = "nv.mma_scaled"

    instruction: str
    code_bits: int
    a: Value
    b: Value
    c: Value
    sa: Value
    sb: Value


@node
class NVCpAsync(VendorOp):
    """`cp.async`: `nbytes` (4, 8 or 16) from global `src` to shared `dst`, of which only the first `src_bytes` are read
    and the rest are zero-filled."""

    mnemonic: ClassVar[str] = "nv.cp_async"

    nbytes: int
    dst: Value
    src: Value
    src_bytes: Value


@node
class NVCpAsyncCommit(VendorOp):
    mnemonic: ClassVar[str] = "nv.cp_async_commit"


@node
class NVCpAsyncWait(VendorOp):
    """Waits until at most `pending` committed groups are in flight."""

    mnemonic: ClassVar[str] = "nv.cp_async_wait"

    pending: Value


@node
class NVCpAsyncWaitAll(VendorOp):
    mnemonic: ClassVar[str] = "nv.cp_async_wait_all"


@node
class NVMbarrierInit(VendorOp):
    """`mbarrier.init`: the barrier at shared `bar` expects `count` arrivals a phase."""

    mnemonic: ClassVar[str] = "nv.mbarrier_init"

    bar: Value
    count: Value


@node
class NVMbarrierArrive(VendorOp):
    """`mbarrier.arrive`: one arrival at shared `bar`. The result is the token of the phase it arrived in."""

    mnemonic: ClassVar[str] = "nv.mbarrier_arrive"

    bar: Value


@node
class NVMbarrierArriveExpectTx(VendorOp):
    """`mbarrier.arrive.expect_tx`: one arrival at shared `bar` that also expects `nbytes` of bulk copies this phase."""

    mnemonic: ClassVar[str] = "nv.mbarrier_arrive_expect_tx"

    bar: Value
    nbytes: Value


@node
class NVMbarrierWait(VendorOp):
    """Tries `mbarrier.try_wait` until the phase `phase` of shared `bar` completes: a token, or with `parity` the
    parity bit of the phase."""

    mnemonic: ClassVar[str] = "nv.mbarrier_wait"

    parity: bool
    bar: Value
    phase: Value


@node
class NVBulkLoad(VendorOp):
    """`cp.async.bulk`: `nbytes` from global `src` to shared `dst`, counted by the barrier at shared `bar`."""

    mnemonic: ClassVar[str] = "nv.bulk_load"

    dst: Value
    bar: Value
    src: Value
    nbytes: Value


@node
class NVTmemAlloc(VendorOp):
    """`tcgen05.alloc.cta_group::1` (one warp): `columns` of tensor memory, whose address it writes at shared `slot`."""

    mnemonic: ClassVar[str] = "nv.tcgen05_alloc"

    columns: int
    slot: Value


@node
class NVTmemRelinquish(VendorOp):
    """`tcgen05.relinquish_alloc_permit` (one warp): this block allocates no more tensor memory."""

    mnemonic: ClassVar[str] = "nv.tcgen05_relinquish"


@node
class NVTmemDealloc(VendorOp):
    """`tcgen05.dealloc` (one warp): the `columns` of tensor memory at the address `taddr`."""

    mnemonic: ClassVar[str] = "nv.tcgen05_dealloc"

    columns: int
    taddr: Value


@node
class NVTmemDescriptor(VendorOp):
    """The 64-bit shared memory descriptor of the K-major tile with no swizzling that starts at shared `tile`, whose
    core matrices of 8 rows by 16 bytes lie `leading` bytes apart along k and `stride` bytes apart along rows."""

    mnemonic: ClassVar[str] = "nv.tcgen05_descriptor"

    leading: int
    stride: int
    tile: Value


@node
class NVTmemMma(VendorOp):
    """`tcgen05.mma.cta_group::1.kind::f16`: one thread starts `a @ b` of the tiles the descriptors `a` and `b` name,
    into the tensor memory at `d`, added to what it holds when `accumulate` is not 0. `idesc` is the instruction
    descriptor (shape and types)."""

    mnemonic: ClassVar[str] = "nv.tcgen05_mma"

    d: Value
    a: Value
    b: Value
    idesc: Value
    accumulate: Value


@node
class NVTmemMmaScaled(VendorOp):
    """`tcgen05.mma.cta_group::1` with `.block_scale`: as `nv.tcgen05_mma` over narrow floats whose rows the scales
    of the tensor memory at `scale_a` (a word for each row of `a`) and `scale_b` (one for each row of `b`) multiply.
    `scales` a row are the instruction's kind: 1 is `kind::mxf8f6f4.scale_vec::1X` (32 of k of 8-bit codes, an e8m0
    byte that the instruction descriptor selects), 2 is `kind::mxf4.scale_vec::2X` (64 of k of e2m1 codes, an e8m0
    byte for each 32, the half word the descriptor selects) and 4 is `kind::mxf4nvf4.scale_vec::4X` (64 of k of e2m1
    codes, an unsigned e4m3 byte for each 16, the whole word)."""

    mnemonic: ClassVar[str] = "nv.tcgen05_mma_scaled"

    scales: int
    d: Value
    a: Value
    b: Value
    idesc: Value
    scale_a: Value
    scale_b: Value
    accumulate: Value


@node
class NVTmemStore(VendorOp):
    """`tcgen05.st.32x32b.x1` then `tcgen05.wait::st` (one warp): `word` at the lane and column `taddr` names, one word
    from each lane of the warp."""

    mnemonic: ClassVar[str] = "nv.tcgen05_store"

    taddr: Value
    word: Value


@node
class NVTmemCommit(VendorOp):
    """`tcgen05.commit`: one arrival at shared `bar` when every earlier `tcgen05.mma` of the thread has completed."""

    mnemonic: ClassVar[str] = "nv.tcgen05_commit"

    bar: Value


@node
class NVTmemLoad(VendorOp):
    """Load columns of the warp's 32 lanes and wait for the result."""

    mnemonic: ClassVar[str] = "nv.tcgen05_load"

    columns: int
    taddr: Value


@node
class NVTmemReduce(VendorOp):
    """Reduce FP32 columns within each lane and wait for the load."""

    mnemonic: ClassVar[str] = "nv.tcgen05_reduce"

    maximum: bool
    keep: bool
    columns: int
    taddr: Value


@node
class NVTmemFence(VendorOp):
    """`tcgen05.fence::after_thread_sync`, or with `before` `tcgen05.fence::before_thread_sync`."""

    mnemonic: ClassVar[str] = "nv.tcgen05_fence"

    before: bool


@node
class NVClusterSync(VendorOp):
    """`barrier.cluster.arrive` then `barrier.cluster.wait`: every thread of the cluster meets."""

    mnemonic: ClassVar[str] = "nv.cluster_sync"


@node
class NVClusterRank(VendorOp):
    """The rank of this block in its cluster (`ctarank`), or with `count` the blocks of the cluster (`nctarank`)."""

    mnemonic: ClassVar[str] = "nv.cluster_rank"

    count: bool


@node
class NVDsmemLoad(VendorOp):
    """The element at shared `ptr` as the block of cluster rank `rank` holds it: `mapa`, then a load."""

    mnemonic: ClassVar[str] = "nv.dsmem_load"

    ptr: Value
    rank: Value


@node
class NVCvtToNarrow(VendorOp):
    """`cvt.rn.satfinite.<format>x2.f32`: the two f32 `hi` and `lo` as the two codes of a narrow float, packed in a u16
    with `lo` in the low byte."""

    mnemonic: ClassVar[str] = "nv.cvt_to_narrow"

    format: NarrowFormat
    hi: Value
    lo: Value


@node
class NVCvtFromNarrow(VendorOp):
    """`cvt.rn.f16x2.<format>x2`: the two codes of a narrow float packed in the u16 `x`, as the two f16 of a u32."""

    mnemonic: ClassVar[str] = "nv.cvt_from_narrow"

    format: NarrowFormat
    x: Value


@node
class VendorFast(VendorOp):
    """A vendor's approximate form of a function on f32, which each dialect spells in its `fast_forms`."""

    mnemonic: ClassVar[str] = "vendor.fast"

    function: str
    args: tuple[Value, ...]


@node
class NVLibdevice(VendorOp):
    """A libm function of a float by libdevice, `__nv_<function>f` or `__nv_<function>`."""

    mnemonic: ClassVar[str] = "nv.libdevice"

    function: str
    args: tuple[Value, ...]


@node
class NVRounded(VendorOp):
    """A binary32 operation rounded in a named direction, `llvm.nvvm.<op>.<mode>.f`."""

    mnemonic: ClassVar[str] = "nv.rounded"

    op: RoundedOp
    mode: Rounding
    args: tuple[Value, ...]


@node
class AppleSimdShuffle(VendorOp):
    """`simd_shuffle`, `_up`, `_down` and `_xor` on a 32-bit word; `lane` is an i16 that Metal reads as one value for
    the delta forms."""

    mnemonic: ClassVar[str] = "apple.simd_shuffle"

    mode: ShuffleMode
    x: Value
    lane: Value


@node
class AppleSimdBallot(VendorOp):
    """`simd_ballot`: the 64-bit mask of the lanes whose flag is set."""

    mnemonic: ClassVar[str] = "apple.simd_ballot"

    pred: Value


@node
class AppleSimdSum(VendorOp):
    """`simd_sum`: the total of `x` over the lanes of the simdgroup, in each. The suffix of the symbol is the dtype of
    `x`: an integer of 8, 16 or 32 bits, or an f16 or f32."""

    mnemonic: ClassVar[str] = "apple.simd_sum"

    x: Value


@node
class AppleSimdPrefixExclusiveSum(VendorOp):
    """`simd_prefix_exclusive_sum`: lane `i` takes the sum of the lanes below it, and lane 0 takes 0."""

    mnemonic: ClassVar[str] = "apple.simd_prefix_exclusive_sum"

    x: Value


@node
class AppleSimdgroupBarrier(VendorOp):
    """`simdgroup_barrier`: waits for every lane of the simdgroup, with the device and threadgroup memory flags."""

    mnemonic: ClassVar[str] = "apple.simdgroup_barrier"


@node
class AppleSimdgroupLoad(VendorOp):
    """An 8x8 block of `elem`s from `src`, a pointer to the block's first element, rows `stride` elements apart, or
    its columns where `transposed` (Metal's `transpose_matrix`)."""

    mnemonic: ClassVar[str] = "apple.simdgroup_load"

    elem: MatrixElement
    src: Value
    stride: Value
    transposed: bool = False


@node
class AppleSimdgroupMultiplyAccumulate(VendorOp):
    """`a @ b + c` of 8x8 blocks, into an f32 block."""

    mnemonic: ClassVar[str] = "apple.simdgroup_multiply_accumulate"

    a: Value
    b: Value
    c: Value


@node
class AppleSimdgroupStore(VendorOp):
    """The f32 block `value` stored at `dst`, a pointer to the block's first element, rows `stride` elements apart."""

    mnemonic: ClassVar[str] = "apple.simdgroup_store"

    value: Value
    dst: Value
    stride: Value


@node
class AppleTile(VendorOp):
    """A tile of `rows` rows of `columns` elements where it lies in memory, `stride` elements from row to row, which
    `matmul2d` reads as it multiplies. The operation reads nothing past those extents."""

    mnemonic: ClassVar[str] = "apple.tile"

    elem: MatrixElement
    src: Value
    stride: Value
    rows: Value
    columns: Value


@node
class AppleTileMultiplyAccumulate(VendorOp):
    """`a @ b`, plus `c` where there is one, of a `rows` by `depth` and a `depth` by `columns` tile by one SIMD-group
    (`matmul2d`). Each lane holds an even share of the elements of the sum, and of an `a` that is a vector of registers.
    `a_crossed` and `b_crossed` name the tiles that lie in memory transposed, `a_shared` and `b_shared` the ones that
    lie in the block's shared memory and not in the device's. `a_columns` and `b_columns` are the columns of a tile as
    it lies in memory, ANY_COLUMNS where only the launch knows them."""

    mnemonic: ClassVar[str] = "apple.tile_multiply_accumulate"

    left: MatrixElement
    right: MatrixElement
    rows: int
    columns: int
    depth: int
    a_crossed: bool
    b_crossed: bool
    a_shared: bool
    b_shared: bool
    a_columns: int
    b_columns: int
    a: Value
    b: Value
    c: Value | None = None


@node
class AppleTilePlaces(VendorOp):
    """The column and the row of each element the calling lane holds of a `rows` by `columns` sum over `depth`, in turn.
    The device decides them by the type of the tiles, whose elements are `elem`."""

    mnemonic: ClassVar[str] = "apple.tile_places"

    elem: MatrixElement
    rows: int
    columns: int
    depth: int


@node
class AppleTileRows(VendorOp):
    """The largest element or the sum, as `op` says, of each row the calling lane holds a part of, over the lanes that
    share the row. `x` is the lane's part of a `rows` by `columns` sum over `depth` of tiles of `elem`."""

    mnemonic: ClassVar[str] = "apple.tile_rows"

    op: CombineOp
    elem: MatrixElement
    rows: int
    columns: int
    depth: int
    x: Value


@node
class AppleMath(VendorOp):
    """A libm function of a float by Metal's precise `air.<function>.f32` (`.f16` for a half)."""

    mnemonic: ClassVar[str] = "apple.math"

    function: str
    args: tuple[Value, ...]


@node
class HostLibm(VendorOp):
    """A libm function of a float by the host's C library, `<function>f` or `<function>`."""

    mnemonic: ClassVar[str] = "host.libm"

    function: str
    args: tuple[Value, ...]
