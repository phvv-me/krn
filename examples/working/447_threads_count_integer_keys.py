"""Count integer keys into bins on the default device, exact against `numpy.bincount`; refuse an unheld key by name

`histogram(keys, bins)` adds 1 to each key's bin with `atomic.add`, so many threads may hit one bin and every count
is still exact. The four keys `[0, 2, 2, 3]` into four bins give `[1, 0, 2, 1]`. With weights the same kernel sums
each key's float32 weight, and small integer weights keep every sum exact in float32. An empty input has zero
counts, and a key outside `range(bins)` raises a ValueError that names the key and the bins before anything launches.
The default device is the GPU when one is usable; `KRN_TARGET=neon` runs the same checks on the CPU, the CPU leg.

Milestone: 4
Topics: histograms, atomic.add, colliding bins, ragged tails, weighted counts, bounds refusal
Needs: 400_threads_update_memory_with_atomics
"""

import logging

import numpy as np

import krn
from krn.lib.histogram import histogram

log = logging.getLogger("447_threads_count_integer_keys")


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    small = krn.tensor(np.array([0, 2, 2, 3], np.int32), device=device)
    counts = histogram(small, 4).numpy()
    np.testing.assert_array_equal(counts, [1, 0, 2, 1])
    log.info("%s keys [0, 2, 2, 3] into 4 bins: %s", level, counts.tolist())

    rng = np.random.default_rng(3)  # seed 3
    for size in (1, 257, 1000):  # a single key, a tail of one past 256, and a block-ragged length
        keys = rng.integers(0, 16, size, dtype=np.int32)
        counts = histogram(krn.tensor(keys, device=device), 16).numpy()
        np.testing.assert_array_equal(counts, np.bincount(keys, minlength=16))
    log.info("%s 1, 257 and 1000 keys over 16 bins agree with bincount", level)

    empty = histogram(krn.tensor(np.zeros(0, np.int32), device=device), 4).numpy()
    np.testing.assert_array_equal(empty, np.zeros(4, np.int32))
    log.info("%s an empty input has zero counts in every bin", level)

    keys = rng.integers(0, 8, 500, dtype=np.int32)  # seed 3
    weights = rng.integers(1, 5, 500).astype(np.float32)  # integer weights of 1 to 4: every sum is exact in float32
    sums = histogram(krn.tensor(keys, device=device), 8, weights=krn.tensor(weights, device=device)).numpy()
    np.testing.assert_array_equal(sums, np.bincount(keys, weights=weights, minlength=8).astype(np.float32))
    log.info("%s 500 weighted keys over 8 bins sum to %s", level, sums.tolist())

    try:
        histogram(krn.tensor(np.array([1, 4], np.int32), device=device), 4)
    except ValueError as error:
        log.info("%s refused before launch: %s", level, error)
    else:
        raise AssertionError("a key outside range(bins) must be refused")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
