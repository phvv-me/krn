"""An atomic names its scope by the memory it touches: block scope on block-shared memory runs, and system scope there
is refused by name at capture on every target, before any launch

`atomic.add` takes its scope from the memory: a block-shared array is seen by one block, and global memory by the
device. The spelled `atomic_system.add` asks for system scope, and block-shared memory cannot hold that: the capture
names the operation, the memory and the scope it does take, on Apple, NVIDIA and the CPU alike, and it fails before any
launch. The legal form, `atomic.add` on the same shared array, runs on the device: 1000 values add into 8 counters of
one block, and the counters equal NumPy's bincount exactly.

Milestone: 4
Topics: atomic scope, block-shared memory, named refusal at capture, scope inference
Needs: 400_threads_update_memory_with_atomics
"""

import logging

import numpy as np

import krn
from krn import Blocks, Vector, atomic, block, kernel, shared_array, targets, thread
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError
from krn.lang.nv import atomic_system

log = logging.getLogger("465_threads_refuse_an_atomic_scope_the_memory_lacks")
THREADS = 256
BINS = 8


@kernel
def block_histogram(values: Vector[T.u32], counts: Vector[T.u32]) -> None:
    bins = shared_array(T.u32, 8)
    t = thread.index().x
    if t < 8:
        bins[t] = 0
    block.sync()
    for round_index in range(4):
        j = t + round_index * 256
        if j < values.shape[0]:
            atomic.add(bins, values[j], 1)
    block.sync()
    if t < 8:
        counts[t] = bins[t]


@kernel
def system_on_shared(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    tile = shared_array(T.u32, 8)
    t = thread.index().x
    tile[t] = x[t]
    atomic_system.add(tile[0], x[t])
    out[t] = tile[0]


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    for target in (targets.Apple.of("apple_m4"), targets.NV.of("sm_120a"), targets.CPU.of("avx512")):
        try:
            capture(system_on_shared, np.zeros(8, np.uint32), np.zeros(8, np.uint32), target=target)
        except CaptureError as error:
            assert "system scope on shared memory" in str(error), str(error)
            assert "it takes block" in str(error), str(error)
            log.info(
                "[capture] %s refuses system scope on block-shared memory: %s", target.arch, str(error).split("\n")[0]
            )
        else:
            raise AssertionError(f"expected a named refusal on {target.arch}")

    rng = np.random.default_rng(0)
    values = rng.integers(0, BINS, 1000, dtype=np.uint32)
    counts = np.zeros(BINS, np.uint32)
    block_histogram[device](values, counts, launch=Blocks(1, threads=THREADS))
    want = np.bincount(values, minlength=BINS).astype(np.uint32)
    np.testing.assert_array_equal(counts, want)
    log.info("%s block scope on shared memory: 1000 values in %d bins equal numpy's bincount", level, BINS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
