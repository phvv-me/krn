"""Atomic updates on the card: histograms, a running maximum, a wrapping ticket counter and a lock

`atomic.add(tensor, index, value)` updates one element as a single indivisible step and returns the value it had. The
same names mean the same on every vendor. A histogram needs many threads to add 1 to one bin, a running maximum of
floats is a compare-and-swap loop on NVIDIA, a ticket counter (`atomic.inc`) wraps at a limit, and a lock
(`atomic.cas`) returns 0 for exactly one thread. Every result is exact: the counts equal `numpy.bincount`, the maximum
equals `max`, the tickets are the expected numbers in some order, and exactly one thread wins the lock. `atomic.plan`
says per target whether an add is native, a compare-and-swap loop or refused, and Apple has no 64-bit atomics, so its
refusal is printed with its reason. On the card a 64-bit histogram starts with a bin at 2**32 - 1, so its add carries
into bit 32 and the count is 2**32, which a 32-bit counter would wrap to 0.

Milestone: 4
Topics: atomics, histograms, atomic plan, 64-bit carry, wrapping counters, locks
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, atomic, grid, kernel, targets
from krn import types as T

log = logging.getLogger("400_threads_update_memory_with_atomics")


@kernel
def histogram(values: Vector[T.i32], bins: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0]:
        atomic.add(bins, values[i], 1)


@kernel
def histogram64(values: Vector[T.i64], bins: Vector[T.i64]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0]:
        atomic.add(bins, values[i], 1)


@kernel
def running_max(x: Vector[T.f32], best: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.max(best, 0, x[i])


@kernel
def tickets(limit: T.u32, counter: Vector[T.u32], mine: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < mine.shape[0]:
        mine[i] = atomic.inc(counter, 0, limit)


@kernel
def take_lock(lock: Vector[T.i32], winners: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < winners.shape[0]:
        old = atomic.cas(lock, 0, 0, 1)
        atomic.add(winners, 0, 1 if old == 0 else 0)


def check_plans() -> None:
    native = atomic.plan(atomic.AtomicOp.ADD, "i32", targets.Target.of("sm_90a"))
    assert native.strategy is atomic.Strategy.NATIVE
    log.info("[inspect] add.i32 on sm_90a: %s", native.strategy)
    refused = atomic.plan(atomic.AtomicOp.ADD, "i64", targets.Target.of("apple_m5"))
    assert refused.strategy is atomic.Strategy.REFUSED
    log.info("[inspect] add.i64 on apple_m5 is refused: %s", refused.reason)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    check_plans()
    rng = np.random.default_rng(0)

    values_host = rng.integers(0, 16, 1000).astype(np.int32)
    bins = np.zeros(16, np.int32)
    histogram[device](values_host, bins, launch=Items(1000))
    np.testing.assert_array_equal(bins, np.bincount(values_host, minlength=16))
    log.info("%s histogram of 1000 values in [0, 16): %s", level, bins.tolist())

    small = np.array([0, 2, 2, 3], np.int32)
    four = np.zeros(4, np.int32)
    histogram[device](small, four, launch=Items(small.size))
    np.testing.assert_array_equal(four, np.bincount(small, minlength=4))
    log.info("%s histogram of 4 values in 4 bins: %s", level, four.tolist())

    x_host = rng.standard_normal(500).astype(np.float32)
    best = np.full(1, -np.inf, np.float32)
    running_max[device](x_host, best, launch=Items(500))
    assert best[0] == x_host.max(), (best[0], x_host.max())
    log.info("%s running max %s equals the maximum of 500 normals", level, best[0])

    counter, mine = np.zeros(1, np.uint32), np.zeros(300, np.uint32)
    tickets[device](3, counter, mine, launch=Items(300))
    assert sorted(mine.tolist()) == sorted(i % 4 for i in range(300)), mine.tolist()
    assert counter[0] == 300 % 4, counter[0]
    log.info("%s 300 tickets with limit 3: each of 0 to 3 issued 75 times, counter ends at %d", level, 300 % 4)

    lock, winners = np.zeros(1, np.int32), np.zeros(1, np.int32)
    take_lock[device](lock, winners, launch=Items(300))
    assert winners[0] == 1, winners[0]
    log.info("%s 300 threads tried the lock, %d won it", level, winners[0])

    add64 = atomic.plan(atomic.AtomicOp.ADD, "i64", device.target)
    if add64.strategy is atomic.Strategy.REFUSED:
        log.info("%s the 64-bit histogram is refused here: %s", level, add64.reason)
    else:
        seed = np.array([0, 2**32 - 1, 0, 0], np.int64)
        wide = seed.copy()
        values64 = np.array([0, 2, 2, 3, 1], np.int64)
        histogram64[device](values64, wide, launch=Items(values64.size))
        np.testing.assert_array_equal(wide, seed + np.bincount(values64, minlength=4))
        assert wide[1] == 2**32, wide
        log.info("%s i64 histogram seeded at 2**32 - 1: counts %s, the add carried into bit 32", level, wide.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
