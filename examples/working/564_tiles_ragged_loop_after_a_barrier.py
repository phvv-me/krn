"""Reverse each group of a block's width through shared memory in a loop whose bound is the length, with a barrier in
each round

The threads of a block stage one group of elements a round in a block-shared array, meet at `block.sync()`, write their
mirrored element, and meet again. The loop runs one round for each started group, a bound that is the array's length,
and the barriers in its body split each thread's work into phases on the CPU, so the loop's test is reached again from
a phase after a barrier. The last round is partial when the length is not a whole number of groups: the threads past
the end stage a zero and write nothing, and still meet the others at both barriers, so a thread inside the array reads
what its mirror staged in this round, never a value an earlier round left. The output must equal NumPy's reversal of
each group of the zero-padded array, exactly, at 32 and at 64 threads.

Milestone: 5
Topics: loops, barriers, shared memory, runtime bounds
Needs: 560_tiles_multiply_ragged_matrices_in_shared_tiles
"""

import logging

import numpy as np

import krn
from krn import Blocks, Const, Vector, block, kernel, shared_array, thread
from krn import types as T

log = logging.getLogger("564_tiles_ragged_loop_after_a_barrier")


@kernel
def reverse_groups(x: Vector[T.i32], out: Vector[T.i32], width: Const[int]) -> None:
    staged = shared_array(T.i32, 64)
    t = thread.index().x
    for step in range(-(-x.shape[0] // width)):
        i = step * width + t
        value = T.i32(0)
        if i < x.shape[0]:
            value = x[i]
        staged[t] = value
        block.sync()
        if i < x.shape[0]:
            out[i] = staged[width - 1 - t]
        block.sync()


def reference(x: np.ndarray, width: int) -> np.ndarray:
    padded = np.zeros(-(-x.size // width) * width, dtype=x.dtype)
    padded[: x.size] = x
    return padded.reshape(-1, width)[:, ::-1].reshape(-1)[: x.size]


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)  # seed 0
    for width in (32, 64):
        for size in (1, 31, 32, 33, 37, 64, 70, 100, 160):
            x = rng.integers(-1000, 1000, size, dtype=np.int32)
            out = np.zeros_like(x)
            reverse_groups[device](x, out, width, launch=Blocks(1, threads=width))
            np.testing.assert_array_equal(out, reference(x, width))
        log.info("%s 1 to 160 values at %d threads: each group reversed, a partial last one too", level, width)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
