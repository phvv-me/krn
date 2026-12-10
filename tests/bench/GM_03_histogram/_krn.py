"""GPU MODE problem 3 in krn: each block counts its share of the codes into a histogram of its own in shared memory,
then adds each of its bins to the global counts once, one lane a bin, so the global atomics are BLOCKS x 256 rather
than one a code (the Triton version's pre-aggregation, in shared memory). A copy of the bins a warp was no faster on
the RTX 5080 (58.7 against 58.3 us, 2026-11-24): the loads, one 4-byte code a thread, bound it, not the adds."""

import os

from kbench import setup

import krn
from krn import Blocks, T, Vector, atomic, block, grid, kernel, shared_array

BINS = 256  # one lane a bin
BLOCKS = 1024  # a few blocks an SM; each strides over the codes the grid shares


@kernel
def histogram(codes: Vector[T.f32], bins: Vector[T.u32], threads: int) -> None:
    local = shared_array(T.u32, BINS)
    lane = block.thread_rank()
    local[lane] = 0
    block.sync()
    for i in range(grid.thread_rank(), codes.shape[0], threads):  # the grid's threads, a step known at capture
        atomic.add(local, T.u32(codes[i]), 1)  # the float code truncates to its bin, as Triton's `.to(tl.int32)`
    block.sync()
    atomic.add(bins, lane, local[lane])


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    blocks = _blocks(codes.size, device.kind == "gpu")

    def counts(codes):
        """The bins counted from zero inside each call, as Triton's and Helion's, never added into an earlier call's."""
        bins = krn.zeros(BINS, dtype=T.u32, device=device)
        histogram(codes, bins, blocks * BINS, launch=Blocks(blocks, threads=BINS))
        return bins

    data.check(bench(counts)(krn.tensor(codes, device=device)).numpy())


def _blocks(codes: int, gpu: bool) -> int:
    """Enough blocks to give each lane a code, at most `BLOCKS` on a GPU and one a core on a CPU, which runs a block's
    threads one after another and suspends each at a barrier: 1,024 blocks cost 1.9 ms at one code on the M4 Pro's CPU
    and one block 34 us, and twelve blocks took a million codes from 1.85 ms to 264 us (2026-12-06)."""
    most = BLOCKS if gpu else os.process_cpu_count() or 1
    return max(1, min(most, -(-codes // BINS)))
