from ...frontend.declarations import native_only
from ...types.numbers.floating import bf16, f16, f32, f64
from ...types.numbers.integer import i32, u1, u16, u32

type Registers4 = tuple[u32, u32, u32, u32]


def shfl_sync_idx(mask: u32, x: u32, lane: u32, clamp: u32) -> u32:
    """`shfl.sync.idx.b32`: the `x` of lane `lane` of the segment `clamp` encodes, read by every lane in `mask`. The
    segment is the spare lanes of the warp in bits 8 and up and its last lane below. NVIDIA GPUs; the portable form is
    `warp.shfl`."""
    native_only("krn.lang.nv.shfl_sync_idx")


def shfl_sync_up(mask: u32, x: u32, delta: u32, clamp: u32) -> u32:
    """`shfl.sync.up.b32`: the `x` of the lane `delta` below this one in its segment, else its own. NVIDIA GPUs; the
    portable form is `warp.shfl_up`."""
    native_only("krn.lang.nv.shfl_sync_up")


def shfl_sync_down(mask: u32, x: u32, delta: u32, clamp: u32) -> u32:
    """`shfl.sync.down.b32`: the `x` of the lane `delta` above this one in its segment, else its own. NVIDIA GPUs; the
    portable form is `warp.shfl_down`."""
    native_only("krn.lang.nv.shfl_sync_down")


def shfl_sync_bfly(mask: u32, x: u32, lane_mask: u32, clamp: u32) -> u32:
    """`shfl.sync.bfly.b32`: the `x` of the lane whose index is this lane's xor `lane_mask`, a butterfly. A partner
    below the segment is read in full, as the hardware does. NVIDIA GPUs; the portable form is `warp.shfl_xor`."""
    native_only("krn.lang.nv.shfl_sync_bfly")


def vote_sync_ballot(mask: u32, pred: u1 | bool) -> u32:
    """`vote.sync.ballot.b32`: bit `i` is set where lane `i` of `mask` has `pred` true. NVIDIA GPUs; the portable form
    is `warp.ballot`."""
    native_only("krn.lang.nv.vote_sync_ballot")


def vote_sync_all(mask: u32, pred: u1 | bool) -> u1:
    """`vote.sync.all.pred`: whether `pred` is true in every lane of `mask`. NVIDIA GPUs; the portable form is
    `warp.all`."""
    native_only("krn.lang.nv.vote_sync_all")


def vote_sync_any(mask: u32, pred: u1 | bool) -> u1:
    """`vote.sync.any.pred`: whether `pred` is true in some lane of `mask`. NVIDIA GPUs; the portable form is
    `warp.any`."""
    native_only("krn.lang.nv.vote_sync_any")


def vote_sync_uni(mask: u32, pred: u1 | bool) -> u1:
    """`vote.sync.uni.pred`: whether `pred` has the same value in every lane of `mask`. NVIDIA GPUs; the portable form
    is `warp.eq`."""
    native_only("krn.lang.nv.vote_sync_uni")


def redux_sync_add(x: u32, mask: u32) -> u32:
    """`redux.sync.add.u32`: the total of `x` over the lanes of `mask`, in each of them, wrapping at 32 bits. Compute
    capability 8.0 (sm_80) and later; the portable form is `warp.sum`."""
    native_only("krn.lang.nv.redux_sync_add")


def redux_sync_min(x: i32, mask: u32) -> i32:
    """`redux.sync.min.s32`: the smallest signed `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_min")


def redux_sync_max(x: i32, mask: u32) -> i32:
    """`redux.sync.max.s32`: the largest signed `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_max")


def redux_sync_umin(x: u32, mask: u32) -> u32:
    """`redux.sync.min.u32`: the smallest unsigned `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_umin")


def redux_sync_umax(x: u32, mask: u32) -> u32:
    """`redux.sync.max.u32`: the largest unsigned `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_umax")


def redux_sync_and(x: u32, mask: u32) -> u32:
    """`redux.sync.and.b32`: the bitwise and of `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_and")


def redux_sync_or(x: u32, mask: u32) -> u32:
    """`redux.sync.or.b32`: the bitwise or of `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_or")


def redux_sync_xor(x: u32, mask: u32) -> u32:
    """`redux.sync.xor.b32`: the bitwise xor of `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_xor")


def movmatrix(x: u32) -> u32:
    """Transpose an 8x8 tile of 16-bit elements. Every lane supplies and receives one packed pair."""
    native_only("krn.lang.nv.movmatrix")


def ldmatrix_x2[E: (f16, bf16)](src: E, trans: bool = False) -> tuple[u32, u32]:
    """`ldmatrix.sync.aligned.m8n8.x2.shared.b16`: two 8x8 blocks of 16-bit elements read from block-shared memory into
    the two registers of each lane. Lane `l` names the 16-byte row `src` points at, for `l` below 16."""
    native_only("krn.lang.nv.ldmatrix_x2")


def ldmatrix_x4[E: (f16, bf16)](src: E, trans: bool = False) -> Registers4:
    """`ldmatrix.sync.aligned.m8n8.x4.shared.b16`: four 8x8 blocks of 16-bit elements read from block-shared memory into
    the four registers of each lane. Lane `l` names the 16-byte row `src` points at."""
    native_only("krn.lang.nv.ldmatrix_x4")


def mma_sync_m16n8k16_f16(a: Registers4, b: tuple[u32, u32], c: tuple[f32, f32, f32, f32]) -> tuple[f32, f32, f32, f32]:
    """`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`: `a @ b + c` of f16 blocks (16x16 by 16x8) into f32
    accumulators, the registers each lane holds as the PTX ISA lays them out. sm_80 and later; the portable form is `@`.
    """
    native_only("krn.lang.nv.mma_sync_m16n8k16_f16")


def mma_sync_m16n8k16_bf16(
    a: Registers4, b: tuple[u32, u32], c: tuple[f32, f32, f32, f32]
) -> tuple[f32, f32, f32, f32]:
    """`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`: `a @ b + c` of bf16 blocks into f32 accumulators. sm_80
    and later; the portable form is `@`."""
    native_only("krn.lang.nv.mma_sync_m16n8k16_bf16")


def mma_sync_m16n8k16_f16_f16(a: Registers4, b: tuple[u32, u32], c: tuple[u32, u32]) -> tuple[u32, u32]:
    """`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`: `a @ b + c` of f16 blocks into f16 accumulators.

    A lane holds rows `lane // 4` and 8 further of the sums, a word of two columns each. GeForce cards run it at twice
    the rate of the form with f32 accumulators. sm_80 and later."""
    native_only("krn.lang.nv.mma_sync_m16n8k16_f16_f16")


def mma_sync_m16n8k32_mxf8(
    a: Registers4, b: tuple[u32, u32], c: tuple[f32, f32, f32, f32], sa: u32, sb: u32
) -> tuple[f32, f32, f32, f32]:
    """MXFP8 warp product with four E4M3 codes per word and one E8M0 scale in the low byte.

    Lane rows and output columns follow `mma_sync_m16n8k64_mxf4`. Each word spans half as many columns of K.
    """
    native_only("krn.lang.nv.mma_sync_m16n8k32_mxf8")


def mma_sync_m16n8k32_s8(a: Registers4, b: tuple[u32, u32], c: tuple[i32, i32, i32, i32]) -> tuple[i32, i32, i32, i32]:
    """`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`: `a @ b + c` of signed 8-bit blocks (16x32 by 32x8) into 32-bit
    integer accumulators that wrap. sm_80 and later; the portable form is `@`."""
    native_only("krn.lang.nv.mma_sync_m16n8k32_s8")


def mma_sync_m16n8k64_mxf4(
    a: Registers4, b: tuple[u32, u32], c: tuple[f32, f32, f32, f32], sa: u32, sb: u32
) -> tuple[f32, f32, f32, f32]:
    """MXFP4 product with the same lane and register layout as `mma_sync_m16n8k64_mxf4nvf4`.
    Bytes 0 and 1 of each scale word hold E8M0 for the first and second 32 codes respectively.
    """
    native_only("krn.lang.nv.mma_sync_m16n8k64_mxf4")


def mma_sync_m16n8k64_mxf4nvf4(
    a: Registers4, b: tuple[u32, u32], c: tuple[f32, f32, f32, f32], sa: u32, sb: u32
) -> tuple[f32, f32, f32, f32]:
    """`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`: `(a * sa)
    @ (b * sb) + c` of e2m1 blocks (16x64 by 64x8) into f32 accumulators, each run of 16 of k multiplied by one e4m3
    scale of its row of `a` and one of its column of `b`. A register holds eight codes, k ascending from its low bits.
    Lane `l` holds the rows `l / 4` of `a` (registers 0 and 2) and `l / 4 + 8` (1 and 3) at the k `8 * (l % 4)` (0 and
    1) and 32 more (2 and 3), the column `l / 4` of `b` at the same k, and of `c` the rows `l / 4` and `l / 4 + 8`
    (registers 0, 1 and 2, 3) at the columns `2 * (l % 4)` and one more. `sa` holds the four scales of the row
    `l / 4 + 8 * (l % 2)` of `a`, read from the lanes with `l % 4` below 2, and `sb` those of the column `l / 4` of
    `b`, read from the lanes with `l % 4` of 0, run `r` of k in byte `r`. PTX reads each scale byte as an unsigned
    e4m3, whose top bit must be zero, and the registers reach it as given. sm_120a; the portable form is `Tile.scaled`.
    """
    native_only("krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4")


def mma_sync_m8n8k4_f64(a: f64, b: f64, c: tuple[f64, f64]) -> tuple[f64, f64]:
    """`mma.sync.aligned.m8n8k4.row.col.f64`: `a @ b + c` of f64 blocks (8x4 by 4x8), one element of each operand a
    lane. sm_80 and later; the portable form is `@`."""
    native_only("krn.lang.nv.mma_sync_m8n8k4_f64")


def cp_async[E: (f16, bf16, f32)](dst: E, src: E, nbytes: int, src_bytes: int | None = None) -> None:
    """`cp.async.ca.shared.global` (`cg` at 16 bytes): copies `nbytes` (4, 8 or 16) from global `src` to block-shared
    `dst`. Pass aligned, contiguous tensor elements as the starting addresses. Short copies zero-fill the tail."""
    native_only("krn.lang.nv.cp_async")


def cp_async_commit_group() -> None:
    """`cp.async.commit_group`: closes the copies this thread has issued since the last commit as one group. sm_80 and
    later."""
    native_only("krn.lang.nv.cp_async_commit_group")


def cp_async_wait_group(n: int) -> None:
    """`cp.async.wait_group`: waits until at most `n` committed groups are still in flight. sm_80 and later."""
    native_only("krn.lang.nv.cp_async_wait_group")


def cp_async_wait_all() -> None:
    """`cp.async.wait_all`: waits for every copy this thread has issued. sm_80 and later."""
    native_only("krn.lang.nv.cp_async_wait_all")


def fast_sqrt(x: f32) -> f32:
    """The square root by `sqrt.approx.f32`, a little off the correctly rounded one. NVIDIA GPUs; `krn.math.sqrt` with
    `method="approx"` picks it."""
    native_only("krn.lang.nv.fast_sqrt")


def fast_recip(x: f32) -> f32:
    """One over `x` by `rcp.approx.ftz.f32`, which flushes float32 subnormals. NVIDIA GPUs; `krn.math.recip` with
    `method="approx"` picks it."""
    native_only("krn.lang.nv.fast_recip")


def fast_div(x: f32, y: f32) -> f32:
    """`x / y` by libdevice's `fdividef`, which is 0 for `|y|` above 2**126. NVIDIA GPUs; `krn.math.div` with
    `method="approx"` is the portable form."""
    native_only("krn.lang.nv.fast_div")


def fast_tanh(x: f32) -> f32:
    """The hyperbolic tangent by `tanh.approx.f32`. sm_75 and later; `krn.math.tanh` picks it."""
    native_only("krn.lang.nv.fast_tanh")


def fast_exp2(x: f32) -> f32:
    """`2**x` by `ex2.approx.f32`, which keeps subnormal results. NVIDIA GPUs; `krn.math.exp2` picks it."""
    native_only("krn.lang.nv.fast_exp2")


def fast_exp2_ftz(x: f32) -> f32:
    """`2**x` by `ex2.approx.ftz.f32`, one instruction, with 0 for a subnormal result. NVIDIA GPUs; `fast_exp2` keeps
    the subnormal in four."""
    native_only("krn.lang.nv.fast_exp2_ftz")


def fast_rsqrt(x: f32) -> f32:
    """One over the square root by `rsqrt.approx.f32`. NVIDIA GPUs; `krn.math.rsqrt` picks it."""
    native_only("krn.lang.nv.fast_rsqrt")


def fast_exp(x: f32) -> f32:
    """`e**x` by libdevice's `__nv_fast_expf`. NVIDIA GPUs; `krn.math.exp` is the portable form."""
    native_only("krn.lang.nv.fast_exp")


def fast_exp10(x: f32) -> f32:
    """`10**x` by libdevice's `__nv_fast_exp10f`. NVIDIA GPUs; `krn.math.exp10` is the portable form."""
    native_only("krn.lang.nv.fast_exp10")


def fast_log(x: f32) -> f32:
    """The natural logarithm by libdevice's `__nv_fast_logf`. NVIDIA GPUs; `krn.math.log` is the portable form."""
    native_only("krn.lang.nv.fast_log")


def fast_log2(x: f32) -> f32:
    """The base-two logarithm by libdevice's `__nv_fast_log2f`. NVIDIA GPUs; `krn.math.log2` picks it."""
    native_only("krn.lang.nv.fast_log2")


def fast_log10(x: f32) -> f32:
    """The base-ten logarithm by libdevice's `__nv_fast_log10f`. NVIDIA GPUs; `krn.math.log10` is the portable form."""
    native_only("krn.lang.nv.fast_log10")


def fast_sin(x: f32) -> f32:
    """The sine by libdevice's `__nv_fast_sinf`, whose error grows with `|x|`. NVIDIA GPUs; `krn.math.sin` with
    `method="approx"` picks it."""
    native_only("krn.lang.nv.fast_sin")


def fast_cos(x: f32) -> f32:
    """The cosine by libdevice's `__nv_fast_cosf`, whose error grows with `|x|`. NVIDIA GPUs; `krn.math.cos` with
    `method="approx"` picks it."""
    native_only("krn.lang.nv.fast_cos")


def fast_tan(x: f32) -> f32:
    """The tangent by libdevice's `__nv_fast_tanf`, whose error grows with `|x|`. NVIDIA GPUs; `krn.math.tan` with
    `method="approx"` picks it."""
    native_only("krn.lang.nv.fast_tan")


def fast_pow(x: f32, y: f32) -> f32:
    """`x ** y` by libdevice's `__nv_fast_powf`. NVIDIA GPUs; `krn.math.pow` is the portable form."""
    native_only("krn.lang.nv.fast_pow")


def cvt_rn_satfinite_e4m3x2_f32(a: f32, b: f32) -> u16:
    """`cvt.rn.satfinite.e4m3x2.f32`: `a` and `b` rounded to nearest even as two e4m3 codes, `b` in the low byte; an
    overflow or an infinity is the largest finite value. sm_89 and later."""
    native_only("krn.lang.nv.cvt_rn_satfinite_e4m3x2_f32")


def cvt_rn_satfinite_e5m2x2_f32(a: f32, b: f32) -> u16:
    """`cvt.rn.satfinite.e5m2x2.f32`: `a` and `b` as two e5m2 codes, `b` in the low byte, saturating. sm_89 and
    later."""
    native_only("krn.lang.nv.cvt_rn_satfinite_e5m2x2_f32")


def cvt_rn_satfinite_e2m3x2_f32(a: f32, b: f32) -> u16:
    """`cvt.rn.satfinite.e2m3x2.f32`: `a` and `b` as two e2m3 codes, `b` in the low byte, saturating. The Blackwell
    parts that list it in `Target.convert` (sm_100a and later)."""
    native_only("krn.lang.nv.cvt_rn_satfinite_e2m3x2_f32")


def cvt_rn_satfinite_e3m2x2_f32(a: f32, b: f32) -> u16:
    """`cvt.rn.satfinite.e3m2x2.f32`: `a` and `b` as two e3m2 codes, `b` in the low byte, saturating. The Blackwell
    parts that list it in `Target.convert` (sm_100a and later)."""
    native_only("krn.lang.nv.cvt_rn_satfinite_e3m2x2_f32")


def cvt_rn_satfinite_e2m1x2_f32(a: f32, b: f32) -> u16:
    """`cvt.rn.satfinite.e2m1x2.f32`: `a` and `b` as two e2m1 codes, `b` in the low nibble, saturating. The Blackwell
    parts that list it in `Target.convert` (sm_100a and later)."""
    native_only("krn.lang.nv.cvt_rn_satfinite_e2m1x2_f32")


def cvt_rn_f16x2_e4m3x2(x: u16) -> u32:
    """`cvt.rn.f16x2.e4m3x2`: the two e4m3 codes of `x` as the two f16 of a u32, the low code in the low half; every
    e4m3 value is exact in f16. sm_89 and later."""
    native_only("krn.lang.nv.cvt_rn_f16x2_e4m3x2")


def cvt_rn_f16x2_e5m2x2(x: u16) -> u32:
    """`cvt.rn.f16x2.e5m2x2`: the two e5m2 codes of `x` as the two f16 of a u32, exactly. sm_89 and later."""
    native_only("krn.lang.nv.cvt_rn_f16x2_e5m2x2")


def cvt_rn_f16x2_e2m3x2(x: u16) -> u32:
    """`cvt.rn.f16x2.e2m3x2`: the two e2m3 codes of `x` as the two f16 of a u32, exactly. sm_100a and later."""
    native_only("krn.lang.nv.cvt_rn_f16x2_e2m3x2")


def cvt_rn_f16x2_e3m2x2(x: u16) -> u32:
    """`cvt.rn.f16x2.e3m2x2`: the two e3m2 codes of `x` as the two f16 of a u32, exactly. sm_100a and later."""
    native_only("krn.lang.nv.cvt_rn_f16x2_e3m2x2")


def cvt_rn_f16x2_e2m1x2(x: u16) -> u32:
    """`cvt.rn.f16x2.e2m1x2`: the two e2m1 codes of `x` as the two f16 of a u32, exactly. sm_100a and later."""
    native_only("krn.lang.nv.cvt_rn_f16x2_e2m1x2")
