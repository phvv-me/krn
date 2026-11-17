"""More specializations than the cache holds: the oldest builds are dropped, and every result still matches NumPy

A kernel argument that is a partial over a scalar kernel is one specialization per constant, and the cache keeps 128
of them. This example passes 140 distinct constants through `transform`, so the oldest builds must be dropped, and
checks each result against NumPy. The first launch's array is read only after the last build, so it must still hold
its own values. Constant 1 is then launched again, which compiles the dropped specialization afresh and must give the
same bits.

Milestone: 1
Topics: specializations, partial arguments, cache eviction, launches in flight
Needs: 155_language_name_a_specialization
"""

import functools
import logging

import numpy as np

import krn
from krn import empty_like, items, kernel
from krn import types as T

log = logging.getLogger("158_language_cap_specializations_under_inflight_launches")
CONSTANTS = 140  # more than the 128 builds the cache keeps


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
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 1.5, 512).astype(np.float32)
    first = transform(x, fn=functools.partial(scale, factor=1.0))
    for k in range(2, CONSTANTS + 1):
        got = transform(x, fn=functools.partial(scale, factor=float(k))).numpy()
        np.testing.assert_array_equal(got, x * np.float32(k))
    np.testing.assert_array_equal(first.numpy(), x)
    again = transform(x, fn=functools.partial(scale, factor=1.0)).numpy()
    np.testing.assert_array_equal(again, x)
    log.info("%s %d constants, each checked; the first launch and the rebuilt one agree with numpy", level, CONSTANTS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
