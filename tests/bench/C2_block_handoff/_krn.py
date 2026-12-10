"""Correctness folder C2 (block hand-off) in krn: an inclusive scan of each block's 256 values, against the serial scan
of common.py. Each warp scans its 32 values with shuffles, and one barrier hands each warp the totals of the warps
before it (`cg.ThreadBlock.inclusive_scan`).

The planted Hillis-Steele variant without its first barrier is refused at capture on every device, naming the buffer
and the barrier to add; tests/integration/test_planted_barrier_scan.py asserts that refusal.
"""

from kbench import setup

import krn
from krn import Blocks, Vector, cg, grid, kernel, math
from krn import types as T
from tests.bench.common.py.block_operands import measure, place_inputs

THREADS = 256


@kernel
def scan_block[E: T.fp](x: Vector[E], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = cg.this_thread_block().inclusive_scan(math.floor(x[i].to(T.f32)).to(T.i32), cg.plus)


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    out = krn.empty(x.shape[0] * x.shape[1], dtype=T.i32, device=device)
    measure(bench, unpack, scan_block, x.reshape(-1), out, launch=Blocks(x.shape[0], threads=THREADS))
    data.check(out.numpy())
