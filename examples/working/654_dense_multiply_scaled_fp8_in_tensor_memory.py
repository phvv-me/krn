"""Multiply e4m3 tiles with an e8m0 scale for each 32 of k in tensor memory, as tcgen05 `kind::mxf8f6f4`

The block-scaled instruction of the datacenter Blackwell chips is not the warp-level `mma.sync` of the RTX 5080 (that
is `Feature.BLOCK_SCALED_MMA`): it is `tcgen05.mma`, and it reads the scales from tensor memory. One block of 4 warps
multiplies a 128 by 64 tile `a` of e4m3 codes with a 64 by 64 tile of weights `b` (n by k), in two multiplies of 32
along k. The scales are `(a * sa) @ (b * sb).T` with one e8m0 byte for each row and each 32 of k. Each warp writes
them to tensor memory with `tcgen05.store`: row `r` is lane `r % 32` of column `r // 32`, the same in all four lane
partitions, and the two scales of a row share a word, one byte each, which the descriptor names for each multiply. The
codes and exponents are small whole numbers, so the product is exact and is compared with the float64 product of the
scaled values bit for bit. A target without tensor memory refuses the kernel by name, which the example checks.

Milestone: 6
Topics: tensor memory, tcgen05, block scaling, matrix instructions, refusals by name
Needs: 653_dense_multiply_in_tensor_memory
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Blocks, block, kernel, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import mbarrier, tcgen05

log = logging.getLogger("654_dense_multiply_scaled_fp8_in_tensor_memory")
M, N, K, RUN = 128, 64, 64, 32


@kernel
def multiply_scaled(a, sa, b, sb, out, idesc: T.u32) -> None:
    a_tile = shared_array(T.u8, 2 * 4096)  # 2 steps of k: 16 groups of 8 rows, 2 core matrices of 8 rows by 16 bytes
    b_tile = shared_array(T.u8, 2 * 2048)
    slot = shared_array(T.u32, 1)
    bar = shared_array(T.u64, 1)
    t = block.thread_rank()
    warp, lane = t // 32, t % 32
    if t < 32:
        tcgen05.alloc(slot[0], 128)
        tcgen05.relinquish()
    if t == 0:
        mbarrier.init(bar[0], 1)
    row, e = t // 16, t % 16  # a thread's row of a core matrix and its byte of that row
    for n in range(
        64
    ):  # round n fills the 128 bytes from n * 128: core matrix n % 2 of group n % 32 // 2, step n // 32
        a_tile[t + T.u32(n) * block.num_threads()] = a[n % 32 // 2 * 8 + row, n // 32 * 32 + n % 2 * 16 + e]
    for n in range(32):
        b_tile[t + T.u32(n) * block.num_threads()] = b[n % 16 // 2 * 8 + row, n // 16 * 32 + n % 2 * 16 + e]
    taddr = slot[0]
    for c in range(4):
        word = sa[c * 32 + lane, 0].to(T.u32) | sa[c * 32 + lane, 1].to(T.u32) << 8
        tcgen05.store(taddr + (warp << 21) + 64 + c, word)
    for c in range(2):
        word = sb[c * 32 + lane, 0].to(T.u32) | sb[c * 32 + lane, 1].to(T.u32) << 8
        tcgen05.store(taddr + (warp << 21) + 72 + c, word)
    thread.fence_proxy_async()
    tcgen05.fence_before()
    block.sync()
    tcgen05.fence_after()
    if t == 0:
        for first in range(2):
            left = tcgen05.descriptor(a_tile[first * 4096], 128, 256)
            right = tcgen05.descriptor(b_tile[first * 2048], 128, 256)
            tcgen05.mma_scaled(taddr, left, right, idesc + T.u32(first) * 0x20000010, taddr + 64, taddr + 72, first > 0)
        tcgen05.commit(bar[0])
    mbarrier.wait_parity(bar[0], 0)
    tcgen05.fence_after()
    for column in range(64):
        out[t, column] = tcgen05.load(taddr + (warp << 21) + column)
    tcgen05.fence_before()
    block.sync()
    if t < 32:
        tcgen05.dealloc(taddr, 128)


def scaled(rng: np.random.Generator, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Codes of small whole numbers, the exponents of their scales and the e8m0 bytes those make."""
    exponents = rng.integers(-2, 3, size=(rows, K // RUN))
    codes = rng.integers(-2, 3, size=(rows, K)).astype(ml_dtypes.float8_e4m3fn)
    return codes, exponents, (exponents + 127).astype(np.uint8)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    a, a_exponents, a_scales = scaled(rng, M)
    b, b_exponents, b_scales = scaled(rng, N)
    values = [
        x.astype(np.float64) * np.repeat(np.exp2(e), RUN, axis=1) for x, e in ((a, a_exponents), (b, b_exponents))
    ]
    want = (values[0] @ values[1].T).astype(np.float32)
    log.info("%s a[0, :6] %s, scales %s, seed 0", level, a[0, :6].astype(int).tolist(), a_exponents[0].tolist())
    out = np.zeros((M, N), np.float32)
    idesc = tcgen05.scaled_instruction(M, N, T.f8e4m3fn)
    arguments = (a.view(np.uint8), a_scales, b.view(np.uint8), b_scales, out, idesc)
    try:
        multiply_scaled(*arguments, launch=Blocks(1, threads=128))
    except TargetError as error:
        assert "TENSOR_MEMORY" in str(error) and device.target.arch in str(error), str(error)
        log.info("%s refused by name: %s", level, str(error).splitlines()[0])
        return
    np.testing.assert_array_equal(out, want)
    log.info(
        "%s %dx%dx%d block-scaled product in tensor memory is exact, out[0, :4] %s", level, M, K, N, out[0, :4].tolist()
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
