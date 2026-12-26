from ...frontend.declarations import native_only
from ...types.numbers.floating import bf16, f16, f32
from ...types.numbers.integer import u32

type Registers4 = tuple[u32, u32, u32, u32]


def redux_sync_or(x: u32, mask: u32) -> u32:
    """`redux.sync.or.b32`: the bitwise or of `x` over the lanes of `mask`. sm_80 and later."""
    native_only("krn.lang.nv.redux_sync_or")


def movmatrix(x: u32) -> u32:
    """Transpose an 8x8 tile of 16-bit elements. Every lane supplies and receives one packed pair."""
    native_only("krn.lang.nv.movmatrix")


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


def fast_exp2_ftz(x: f32) -> f32:
    """`2**x` by `ex2.approx.ftz.f32`, one instruction, with 0 for a subnormal result. NVIDIA GPUs; `fast_exp2` keeps
    the subnormal in four."""
    native_only("krn.lang.nv.fast_exp2_ftz")
