"""The width and depth of a launch, read before it runs: how many threads start, and how long a chain each one runs

`explain()` reports two numbers of a launch without running it. `threads` is its width, the grid times the threads of
a block. `passes` is its depth, the loop passes one of those threads runs in sequence: loops in a row add, nested loops
multiply, and the items of an `items` loop are shared by the threads. A thread waits for the loads of each pass in turn,
so the time of a launch is at least its depth times one load latency, however wide it is. A map has a depth of a few
passes at most and a great width. A row folded by one thread has the depth of the row and, for one row, a single busy
thread: `explain()` says so in the row it prints beside the number, which is the sign to split the fold over lanes. The
counts are compared with the loops as written, and each kernel is then run and checked against NumPy.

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
    for i in items(x.shape[0]):
        out[i] = 2 * x[i]


@kernel
def row_sums_and_peaks(x: Matrix[T.f32], sums: Vector[T.f32], peaks: Vector[T.f32]) -> None:
    for r in items(x.shape[0]):
        total = T.f32(0)
        for c in range(x.shape[1]):
            total += x[r, c]
        sums[r] = total
        peak = x[r, 0]
        for c in range(x.shape[1]):
            peak = max(peak, x[r, c])
        peaks[r] = peak


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)  # seed 0
    source = rng.standard_normal(ELEMENTS).astype(np.float32)
    x, out = krn.tensor(source, device=device), krn.empty(ELEMENTS, dtype=T.f32, device=device)
    wide = double[device].explain(x, out)
    assert wide.threads * wide.passes >= ELEMENTS  # the threads cover every item between them
    assert wide.passes == -(-ELEMENTS // wide.threads)
    log.info("%s the map starts %d threads, and each runs %d passes", level, wide.threads, wide.passes)

    row = rng.standard_normal((1, COLUMNS)).astype(np.float32)
    matrix = krn.tensor(row, device=device)
    sums, peaks = (krn.empty(1, dtype=T.f32, device=device) for _ in range(2))
    deep = row_sums_and_peaks[device].explain(matrix, sums, peaks)
    assert deep.passes == 2 * COLUMNS  # two loops in a row over the columns, in the one thread that owns the row
    log.info("%s the row fold starts %d threads, and one runs %d passes", level, deep.threads, deep.passes)
    for name, value, why in deep.parallelism:
        log.info("%s %s: %s (%s)", level, name, value, why)

    double[device](x, out)
    row_sums_and_peaks[device](matrix, sums, peaks)
    np.testing.assert_array_equal(out.numpy(), 2 * source)
    np.testing.assert_allclose(sums.numpy(), row.sum(axis=1, dtype=np.float64), rtol=1e-4)
    np.testing.assert_array_equal(peaks.numpy(), row.max(axis=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
