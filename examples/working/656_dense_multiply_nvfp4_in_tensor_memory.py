"""Multiply NVFP4 tiles in tensor memory: e2m1 codes with an e4m3 scale for each 16 of k, as tcgen05 `kind::mxf4nvf4`

NVFP4 holds a value in 4 bits (e2m1, two codes a byte, k ascending from the low bits) and gives each run of 16 of k
one unsigned e4m3 scale. The datacenter Blackwell chips and the Jetson Thor multiply it in `tcgen05.mma`, 64 of k an
instruction, with the four scales of each row in one word of tensor memory. One block of 4 warps multiplies a 128 by
128 tile `a` with a 64 by 128 tile of weights `b` (n by k), in two multiplies of 64 along k, and each multiply reads
its own scale columns. The codes and scales are small dyadic numbers, so the product is exact and is compared with
the float64 product of the scaled values bit for bit. A target without tensor memory refuses the kernel by name
(the RTX 5080 multiplies NVFP4 in `mma.sync`, which is `Tile.scaled`), and the example checks that refusal.

Milestone: 6
Topics: tensor memory, tcgen05, NVFP4, block scaling, matrix instructions, refusals by name
Needs: 654_dense_multiply_scaled_fp8_in_tensor_memory
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Blocks, block, kernel, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import mbarrier, tcgen05

log = logging.getLogger("656_dense_multiply_nvfp4_in_tensor_memory")
M, N, K, RUN = 128, 64, 128, 16


@kernel
def multiply_nvfp4(a: T.mu8, sa: T.mu32, b: T.mu8, sb: T.mu32, out: T.mf32, idesc: T.u32) -> None:
    a_tile = shared_array(T.u8, 2 * 4096)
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
    row, e = t // 16, t % 16
    for n in range(64):
        a_tile[t + T.u32(n) * block.num_threads()] = a[n % 32 // 2 * 8 + row, n // 32 * 32 + n % 2 * 16 + e]
    for n in range(32):
        b_tile[t + T.u32(n) * block.num_threads()] = b[n % 16 // 2 * 8 + row, n // 16 * 32 + n % 2 * 16 + e]
    block.sync()
    taddr = slot[0]
    for first in range(2):
        for c in range(4):
            tcgen05.store(taddr + (warp << 21) + 64 + first * 4 + c, sa[c * 32 + lane, first])
        for c in range(2):
            tcgen05.store(taddr + (warp << 21) + 72 + first * 2 + c, sb[c * 32 + lane, first])
    thread.fence_proxy_async()
    tcgen05.fence_before()
    block.sync()
    tcgen05.fence_after()
    if t == 0:
        for first in range(2):
            left = tcgen05.descriptor(a_tile[first * 4096], 128, 256)
            right = tcgen05.descriptor(b_tile[first * 2048], 128, 256)
            step = T.u32(first)
            tcgen05.mma_scaled(taddr, left, right, idesc, taddr + 64 + step * 4, taddr + 72 + step * 2, first > 0, 4)
        tcgen05.commit(bar[0])
    mbarrier.wait_parity(bar[0], 0)
    tcgen05.fence_after()
    for column in range(64):
        out[t, column] = tcgen05.load(taddr + (warp << 21) + column)
    tcgen05.fence_before()
    block.sync()
    if t < 32:
        tcgen05.dealloc(taddr, 128)


def nvfp4(rng: np.random.Generator, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The values of `rows` rows of NVFP4, their codes two a byte and their four e4m3 scales a word of 64 of k."""
    codes = rng.integers(0, 16, size=(rows, K)).astype(np.uint8)
    scales = rng.choice(np.array([0.5, 0.75, 1.0, 1.5, 2.0]), size=(rows, K // RUN)).astype(ml_dtypes.float8_e4m3fn)
    values = codes.view(ml_dtypes.float4_e2m1fn).astype(np.float64) * np.repeat(scales.astype(np.float64), RUN, axis=1)
    packed = codes[:, 0::2] | codes[:, 1::2] << 4
    return values, packed, np.ascontiguousarray(scales).view(np.uint32)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    a_values, a, sa = nvfp4(rng, M)
    b_values, b, sb = nvfp4(rng, N)
    want = (a_values @ b_values.T).astype(np.float32)
    log.info("%s a[0, :6] %s, its first scale %s, seed 0", level, a_values[0, :6].tolist(), hex(int(sa[0, 0]) & 0xFF))
    out = np.zeros((M, N), np.float32)
    idesc = tcgen05.scaled_instruction(M, N, T.f4e2m1x2, scale=T.f8e4m3fn)
    try:
        multiply_nvfp4(a, sa, b, sb, out, idesc, launch=Blocks(1, threads=128))
    except TargetError as error:
        assert "TENSOR_MEMORY" in str(error) and device.target.arch in str(error), str(error)
        log.info("%s refused by name: %s", level, str(error).splitlines()[0])
        return
    np.testing.assert_array_equal(out, want)
    log.info("%s %dx%dx%d NVFP4 product in tensor memory is exact, out[0, :4] %s", level, M, K, N, out[0, :4].tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
