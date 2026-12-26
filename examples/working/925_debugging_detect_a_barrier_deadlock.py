"""Two paths of a block at two different barriers: a deadlock that krn refuses before launch

`block.sync()` waits for every thread of the block. If the even threads reach one barrier and the odd threads
another (`block.sync()` against `block.count(...)`), each group waits for the other forever, and on a GPU the kernel
hangs or goes on with garbage, the bug `compute-sanitizer --tool synccheck` exists for. krn refuses the divergent
barrier in its collectives pass, at the `block.sync()` line, before any thread runs, so synccheck has none
to report. The first kernel has the bug, and `explain` reads its refusal without launching it. A sum over the block that
only some threads join waits the same way, and is refused the same way. The last kernel is the usual fix: every thread
reaches the same barrier and only the work is conditional, and it runs on the device.

Milestone: 4
Topics: barriers, deadlock
Needs: 420_threads_reduce_a_block_through_shared_memory
"""

import logging

import numpy as np

import krn
from krn import Items, T, block, kernel, thread
from krn.errors import CaptureError

log = logging.getLogger("925_debugging_detect_a_barrier_deadlock")


@kernel
def broken(out: T.vu32) -> None:
    if thread.index().x % 2 == 0:
        block.sync()
    else:
        out[thread.index().x] = block.count(True)


@kernel
def joined_by_some(x: T.vu32, out: T.vu32) -> None:
    if thread.index().x > 3:
        out[thread.index().x] = block.sum(x[thread.index().x])


@kernel
def fixed(out: T.vu32) -> None:
    odd = block.count(thread.index().x % 2 == 1)
    if thread.index().x % 2 == 0:
        out[thread.index().x] = odd


def main() -> None:
    device = krn.device()
    out = np.zeros(256, np.uint32)
    for divergent, arguments, name in ((broken, (out,), "block.sync"), (joined_by_some, (out, out), "block.sum")):
        try:
            divergent.explain(*arguments, launch=Items(256))
        except CaptureError as stuck:
            assert name in str(stuck) and "runtime `if`" in str(stuck), str(stuck)
            log.info("[device %s] %s: %s", device.target.arch, name, str(stuck).replace("; ", "\n        "))
        else:
            raise AssertionError(f"expected a refusal of the divergent {name} before launch")
    fixed(out, launch=Items(256))
    assert (out[0::2] == 256 // 2).all() and (out[1::2] == 0).all(), out.tolist()
    log.info("[device %s] fixed: every even thread read the count %d", device.target.arch, int(out[0]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
