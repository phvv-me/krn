"""Evicting compiled builds past the cache cap leaves a launch that is still running correct and readable

The cache keeps 128 builds and drops the oldest when a 129th is needed. A launch on a large array is started and not
read, then 140 specializations of its kernel are built, which evicts the oldest builds while that launch may still be
running. The launch, which holds its own loaded kernel, still produces the values of its input, and the specializations
built after the eviction agree with NumPy. Reading the first result after the builds gives the right bits, and so does a
rebuilt specialization of the first constant.

Milestone: 8
Topics: cache eviction, specializations past the cap, in-flight launches, results read after eviction
Needs: 158_language_cap_specializations_under_inflight_launches
"""

import functools
import logging

import numpy as np

import krn
from krn import empty_like, items, kernel
from krn import types as T

log = logging.getLogger("851_launch_evict_builds_under_inflight_launches")
CONSTANTS = 140  # more than the 128 builds the cache keeps
LARGE = 1 << 22  # long enough that the first launch is still running when the builds start


@kernel
def scale(x: T.f32, factor: T.f32) -> T.f32:
    return x * factor


@kernel
def transform(x: T.vf32, fn: krn.Kernel[[T.f32], T.f32]) -> T.vf32:
    y = empty_like(x)
    for i in items(x.shape[0]):
        y[i] = fn(x[i])
    return y


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(1)
    big = rng.uniform(0.5, 1.5, LARGE).astype(np.float32)
    small = rng.uniform(0.5, 1.5, 512).astype(np.float32)
    in_flight = transform(big, fn=functools.partial(scale, factor=1.0))  # not read yet
    for k in range(2, CONSTANTS + 1):
        got = transform(small, fn=functools.partial(scale, factor=float(k))).numpy()
        np.testing.assert_array_equal(got, small * np.float32(k))
    np.testing.assert_array_equal(in_flight.numpy(), big)
    rebuilt = transform(small, fn=functools.partial(scale, factor=1.0)).numpy()
    np.testing.assert_array_equal(rebuilt, small)
    log.info(
        "%s %d constants past the cap of 128; the early launch reads back its input, and a rebuild agrees",
        level,
        CONSTANTS,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
