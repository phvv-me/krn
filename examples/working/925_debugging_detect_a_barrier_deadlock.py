"""Two paths of a block at two different barriers: a deadlock that krn refuses before launch

`block.sync()` waits for every thread of the block. If the even threads reach one barrier and the odd threads
another (`block.sync()` against `block.count(...)`), each group waits for the other forever, and on a GPU the kernel
hangs or goes on with garbage, the bug `compute-sanitizer --tool synccheck` exists for. krn refuses the divergent
barrier in its collectives pass, at the `block.sync()` line, before any thread runs, so synccheck has none
to report. The first kernel has the bug, and `explain` reads its refusal without launching it. The second is the usual
fix: every thread reaches the same barrier and only the work is conditional, and it runs on the device.

Milestone: 4
Topics: barriers, deadlock
Needs: 420_threads_reduce_a_block_through_shared_memory
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, block, kernel, thread
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("925_debugging_detect_a_barrier_deadlock")


@kernel
def broken(out: Vector[T.u32]) -> None:
    if thread.index().x % 2 == 0:
        block.sync()
    else:
        out[thread.index().x] = block.count(T.u1(True))


@kernel
def fixed(out: Vector[T.u32]) -> None:
    odd = block.count(T.u1(thread.index().x % 2 == 1))
    if thread.index().x % 2 == 0:
        out[thread.index().x] = odd


# Cases
# C1 Input: 256 threads of one block; `broken` splits them over two barriers, `fixed` sends every thread to block.count.
# C2 Types and levels: u32 counts; level device.
# C3 Oracle: 256 // 2 = 128 odd threads, counted by hand.
# C4 Metric: == on the counts; `in` tests on the refusal text.
# C5 Conditioning: none, the values are integers.
# C6 Failures: the split barriers are refused before launch, naming the barrier that some threads skip.
def main() -> None:
    device = krn.device()
    out = np.zeros(256, np.uint32)
    try:
        broken[device].explain(out, launch=Items(256))
    except CaptureError as stuck:
        assert "block.sync" in str(stuck) and "runtime `if`" in str(stuck), str(stuck)
        log.info("[device %s] broken: %s", device.target.arch, str(stuck).replace("; ", "\n        "))
    else:
        raise AssertionError("expected a refusal of the divergent barrier before launch")
    fixed[device](out, launch=Items(256))
    assert (out[0::2] == 256 // 2).all() and (out[1::2] == 0).all(), out.tolist()
    log.info("[device %s] fixed: every even thread read the count %d", device.target.arch, int(out[0]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
