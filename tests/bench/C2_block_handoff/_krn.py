"""Correctness folder C2 (block hand-off) in krn: an inclusive scan of each block's 256 values in shared memory, against
the serial scan of common.py. Each of the eight Hillis-Steele steps reads a neighbour's slot, a barrier orders that read
before the store that refills the slot, and a second barrier orders the store before the next step's reads.

The planted variant without the first barrier is refused at capture on every device, naming the buffer and the barrier
to add; tests/integration/test_planted_barrier_scan.py asserts that refusal.
"""

from kbench import setup

import krn
from krn import Blocks, Vector, block, grid, kernel, math, shared_array, thread
from krn import types as T
from tests.bench.common.py.block_operands import measure, place_inputs

THREADS = 256


@kernel
def scan_block[E: T.fp](x: Vector[E], out: Vector[T.i32]) -> None:
    s = shared_array(T.i32, 256)
    t = thread.index().x
    s[t] = math.floor(x[grid.thread_rank()].to(T.f32)).to(T.i32)
    block.sync()
    for step in range(8):
        offset = 1 << step
        if t >= offset:  # noqa: SIM108 the load stays in the arm that runs; t - offset wraps for lanes below offset
            add = s[t - offset]
        else:
            add = 0
        block.sync()
        s[t] += add
        block.sync()
    out[grid.thread_rank()] = s[t]


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    out = krn.empty(x.shape[0] * x.shape[1], dtype=T.i32, device=device)
    measure(bench, unpack, scan_block, x.reshape(-1), out, launch=Blocks(x.shape[0], threads=THREADS))
    data.check(out.numpy())
