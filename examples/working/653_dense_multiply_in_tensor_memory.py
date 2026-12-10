"""Multiply two bf16 tiles in tensor memory: the fifth-generation tensor cores of sm_100a and sm_110a, tcgen05

One block of 4 warps multiplies a 128 by 64 tile `a` with a 64 by 64 tile of weights `b` (stored n by k), in four steps
of 16 along k. Each thread stores its row of `a` to shared memory as core matrices of 8 rows by 16 bytes, the layout
`krn.lang.nv.tcgen05.descriptor` names with its two byte offsets. A warp allocates 64 columns of tensor memory, and one
thread issues `tcgen05.mma` for each step and then `tcgen05.commit`, which makes an mbarrier count the completion of the
four products. Every thread waits on the barrier, and each warp reads its 32 lanes of the accumulator back with
`tcgen05.load` and stores them to the output, as a thread of the SIMT kernels does. The operands hold small whole
numbers, so each product and sum is exact and the result must equal the NumPy product bit for bit. A target without
tensor memory (the RTX 5080 and every other target but sm_100a, sm_103a, sm_107a and sm_110a) refuses the kernel by
name, naming `TENSOR_MEMORY` and the target, and the example checks that refusal.

Milestone: 6
Topics: tensor memory, tcgen05, matrix instructions, mbarrier, refusals by name
Needs: 420_threads_reduce_a_block_through_shared_memory
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Blocks, block, kernel, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import mbarrier, tcgen05

log = logging.getLogger("653_dense_multiply_in_tensor_memory")
M, N, K = 128, 64, 64


@kernel
def multiply_in_tensor_memory(a, b, out, idesc: T.u32) -> None:
    a_tile = shared_array(T.bf16, 4 * 2048)  # 4 steps of k, each 128 rows of 2 core matrices of 64 elements
    b_tile = shared_array(T.bf16, 4 * 1024)
    slot = shared_array(T.u32, 1)
    bar = shared_array(T.u64, 1)
    t = block.thread_rank()
    warp = t // 32
    if t < 32:
        tcgen05.alloc(slot[0], 64)
        tcgen05.relinquish()
    if t == 0:
        mbarrier.init(bar[0], 1)
    rows, chunk, lane = t % 64 // 8, t // 64 * 8, t % 8  # a thread's row of a core matrix, its half of k, its element
    for n in range(
        64
    ):  # round n fills the 128 elements from n * 128, one for each thread: group n % 16 of step n // 16
        a_tile[t + T.u32(n) * block.num_threads()] = a[n % 16 * 8 + rows, n // 16 * 16 + chunk + lane]
    for n in range(32):
        b_tile[t + T.u32(n) * block.num_threads()] = b[n % 8 * 8 + rows, n // 8 * 16 + chunk + lane]
    thread.fence_proxy_async()
    tcgen05.fence_before()
    block.sync()
    tcgen05.fence_after()
    taddr = slot[0]
    if t == 0:
        for first in range(4):
            left = tcgen05.descriptor(a_tile[first * 2048], 128, 256)
            right = tcgen05.descriptor(b_tile[first * 1024], 128, 256)
            tcgen05.mma(taddr, left, right, idesc, first > 0)
        tcgen05.commit(bar[0])
    mbarrier.wait_parity(bar[0], 0)
    tcgen05.fence_after()
    for column in range(64):
        out[t, column] = tcgen05.load(taddr + (warp << 21) + column)
    tcgen05.fence_before()
    block.sync()
    if t < 32:
        tcgen05.dealloc(taddr, 64)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    a = rng.integers(-3, 4, size=(M, K)).astype(ml_dtypes.bfloat16)
    b = rng.integers(-3, 4, size=(N, K)).astype(ml_dtypes.bfloat16)
    want = a.astype(np.float32) @ b.astype(np.float32).T
    log.info("%s a[0, :8] %s, b[0, :8] %s, seed 0", level, a[0, :8].astype(int).tolist(), b[0, :8].astype(int).tolist())
    out = np.zeros((M, N), np.float32)
    idesc = tcgen05.instruction(M, N, T.bf16)
    try:
        multiply_in_tensor_memory(a, b, out, idesc, launch=Blocks(1, threads=128))
    except TargetError as error:
        assert "TENSOR_MEMORY" in str(error) and device.target.arch in str(error), str(error)
        log.info("%s refused by name: %s", level, str(error).splitlines()[0])
        return
    np.testing.assert_array_equal(out, want)
    log.info("%s %dx%dx%d product in tensor memory is exact, out[0, :4] %s", level, M, K, N, out[0, :4].tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
