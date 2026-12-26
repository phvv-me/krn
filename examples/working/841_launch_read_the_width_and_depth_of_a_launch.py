"""The width and depth of a launch, read before it runs: how many threads start, and how long a chain each one runs

`explain()` reports two numbers of a launch without running it. `threads` is its width, the grid times the threads of
a block. `passes` is its depth, the loop passes one of those threads runs in sequence: loops in a row add, nested loops
multiply, and the items of an `items` loop are shared by the threads. A thread waits for the loads of each pass in turn,
so the time of a launch is at least its depth times one load latency, however wide it is. A map has a depth of a few
passes at most and a great width. A value that each pass makes from the one before, as a smoothed level, has the depth
of its row and, for one row, a single busy thread: `explain()` says so in the row beside the number. A plain sum has no
such depth, since its threads share the row. The counts are compared with the loops as written, and each kernel is then
run and checked against NumPy.

Milestone: 7
Topics: explain, launch width, launch depth, loop passes
Needs: 840_launch_split_a_call_into_wait_and_device_time
"""

import logging

import numpy as np

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T

ELEMENTS, COLUMNS = 1 << 16, 4096
log = logging.getLogger("841_launch_read_the_width_and_depth_of_a_launch")


@kernel
def double(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = 2 * x[i]


@kernel
def smoothed(x: Matrix[T.f32], levels: Vector[T.f32]) -> None:
    for r in items(x.shape[0]):
        level = 0.0
        for c in range(x.shape[1]):
            level = 0.75 * level + 0.25 * x[r, c]
        levels[r] = level


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    source = rng.standard_normal(ELEMENTS).astype(np.float32)
    x, out = krn.tensor(source), krn.empty(ELEMENTS, dtype=T.f32)
    wide = double.explain(x, out)
    assert wide.threads * wide.passes >= ELEMENTS
    assert wide.passes == -(-ELEMENTS // wide.threads)
    log.info("%s the map starts %d threads, and each runs %d passes", level, wide.threads, wide.passes)

    row = rng.standard_normal((1, COLUMNS)).astype(np.float32)
    matrix, levels = krn.tensor(row), krn.empty(1, dtype=T.f32)
    deep = smoothed.explain(matrix, levels)
    assert deep.passes == COLUMNS
    log.info("%s the recurrence starts %d threads, and one runs %d passes", level, deep.threads, deep.passes)
    for name, value, why in deep.parallelism:
        log.info("%s %s: %s (%s)", level, name, value, why)

    double(x, out)
    smoothed(matrix, levels)
    np.testing.assert_array_equal(out.numpy(), 2 * source)
    expected = 0.0
    for each in row[0].astype(np.float64):
        expected = 0.75 * expected + 0.25 * each
    np.testing.assert_allclose(levels.numpy(), [expected], rtol=1e-4)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
