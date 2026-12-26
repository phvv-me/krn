"""Totals into a one-element vector: `full` starts it at 0, atomics add each item into it, and `.item()` reads it

A kernel returns arrays, so a scalar result is a one-element vector: `total = full(1, 0, dtype=T.u32)` makes an array of
zeros for the launch, and the body may add into it from every item. Each item adds its value with
`atomic.add`, so the adds run in any order on any thread and every item lands once. Integer addition is exact, so the
total equals the sum in Python integers, and `.item()` hands it back as a Python int. A second total counts the items
above a threshold: the same reduction with a predicate, where only some items add. The values stay below 2**16 with
5000 of them, so the total never leaves 32 bits.

Milestone: 1
Topics: reductions, full, atomics, item
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import atomic, full, items, kernel
from krn import types as T

log = logging.getLogger("220_numerics_total_into_a_one_element_vector")


@kernel
def sum_values(x: T.vu32) -> T.vu32:
    total = full(1, 0, dtype=T.u32)
    for i in items(x):
        atomic.add(total, 0, x[i])
    return total


@kernel
def count_above(x: T.vu32, threshold: int) -> T.vu32:
    count = full(1, 0, dtype=T.u32)
    for i in items(x):
        if x[i] > threshold:
            atomic.add(count, 0, 1)
    return count


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(0)
    values = rng.integers(0, 2**16, 5000, dtype=np.uint32)

    total = sum_values(values).item()
    assert total == int(values.sum(dtype=np.uint64)), total
    log.info("%s the sum of %d values is %d, as Python integers give", level, values.size, total)

    threshold = 40000
    count = count_above(values, threshold).item()
    assert count == int(np.count_nonzero(values > threshold)), count
    log.info("%s %d values exceed %d, as numpy counts", level, count, threshold)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
