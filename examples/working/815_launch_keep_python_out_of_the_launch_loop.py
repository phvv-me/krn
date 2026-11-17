"""Keeping the Python in the loop out of the way: three paths for one saxpy, each timed with benchmark samples

The host side of a GPU program is Python, and its cost is the per-launch overhead. Three paths are timed here, each over
`ITERATIONS` samples after `WARMUP` untimed calls. The slow path, `saxpy[device](a, x, y)`, infers the geometry and
looks the specialization up on every call. The fast path, `launcher(a, x, y)`, holds the geometry, so a call looks up
one cached plan and marshals the arguments. The bound path binds the arguments once with `bind(...)`, after which
`bound()` is one driver call with no allocation, and `rebind(...)` overwrites the encoded pointers in place for the next
batch. The first call of any path compiles the kernel and caches it by content hash, and the warm-up calls keep that out
of the samples. Every call adds 0.5 x to y, so after the warm-up and the samples each y must equal the same update
repeated in NumPy, bit for bit: 0.5 x is exact in float32, so the fused multiply-add rounds once, as the NumPy add does.
The times describe this card and this run, so they are logged as observations.

Milestone: 7
Topics: launch overhead, bind, rebind, benchmark samples, specialization cache
Needs: 115_language_chain_tile_methods_and_update_in_place
"""

import logging
from collections.abc import Sequence

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.profile import benchmark

log = logging.getLogger("815_launch_keep_python_out_of_the_launch_loop")
ITERATIONS, WARMUP = 5, 2


@kernel
def saxpy(a: T.f32, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        y[i] = math.fma(a, x[i], y[i])


def serve(xs: Sequence[Vector[T.f32]], ys: Sequence[Vector[T.f32]], a: T.f32, size: int) -> None:
    """The loop: one `bind` before it, one pointer rewrite and one driver call per batch."""
    bound = krn.device().launcher(saxpy, Items(size)).bind(a, xs[0], ys[0])  # captures, compiles and encodes
    bound()
    for x, y in zip(xs[1:], ys[1:], strict=True):
        bound.rebind(a, x, y)
        bound()


def repeated(x: np.ndarray, y: np.ndarray, calls: int) -> np.ndarray:
    """y after `calls` updates y = 0.5 x + y in float32, one rounding per update as the fused multiply-add rounds."""
    for _ in range(calls):
        y = np.float32(0.5) * x + y
    return y


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)  # seed 0
    size = 1000  # not a multiple of a block's threads, so the last block is partly idle
    a = 0.5
    x_hosts = [rng.standard_normal(size).astype(np.float32) for _ in range(5)]
    y_hosts = [rng.standard_normal(size).astype(np.float32) for _ in range(5)]
    xs = [krn.tensor(x, device=device) for x in x_hosts]
    ys = [krn.tensor(y, device=device, copy=True) for y in y_hosts]  # the CPU shares a host array: each y gets a copy
    serve(xs, ys, T.f32(a), size)
    for x, y0, y in zip(x_hosts, y_hosts, ys, strict=True):
        np.testing.assert_array_equal(y.numpy(), 0.5 * x + y0)
    log.info("%s one bind and %d rebinds served %d batches of %d elements", level, len(xs) - 1, len(xs), size)

    x_host, y_host = x_hosts[0], y_hosts[0]
    x = xs[0]
    y_slow, y_fast, y_bound = (krn.tensor(y_host, device=device, copy=True) for _ in range(3))
    launcher = device.launcher(saxpy, Items(size))
    bound = launcher.bind(a, x, y_bound)
    cases = {
        "slow": lambda: saxpy[device](a, x, y_slow),
        "fast": lambda: launcher(a, x, y_fast),
        "bound": bound,
    }
    samples = {
        label: benchmark(fn, label=label, iters=ITERATIONS, warmup=WARMUP, sync=device.sync)
        for label, fn in cases.items()
    }
    calls = WARMUP + ITERATIONS
    for label, y in (("slow", y_slow), ("fast", y_fast), ("bound", y_bound)):
        np.testing.assert_array_equal(y.numpy(), repeated(x_host, y_host, calls))
        sample = samples[label]
        log.info(
            "%s %-5s path: %d timed samples, mean %.1f us, min %.1f us (observations, not a claim)",
            level,
            label,
            sample.runs,
            sample.mean_us,
            sample.min_us,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
