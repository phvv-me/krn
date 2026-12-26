"""Keeping the Python in the loop out of the way: three paths for one saxpy

The host side of a GPU program is Python, and its cost is the per-launch overhead. The slow path, `saxpy(a, x, y)`,
infers the geometry and looks the specialization up on every call. The fast path, `launcher(a, x, y)`, holds the
geometry, so a call looks up one cached plan and marshals the arguments. The bound path binds the arguments once with
`bind(...)`, after which `bound()` is one driver call with no allocation, and `rebind(...)` overwrites the encoded
pointers in place for the next batch. The first call of any path compiles the kernel and caches it by content hash.
Every call adds 0.5 x to y, so after `CALLS` of them each y must equal the same update repeated in NumPy, bit for bit:
0.5 x is exact in float32, so the fused multiply-add rounds once, as the NumPy add does.

Milestone: 7
Topics: launch overhead, bind, rebind, specialization cache
Needs: 115_language_chain_tile_methods_and_update_in_place
"""

import logging
from collections.abc import Sequence

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T

log = logging.getLogger("815_launch_keep_python_out_of_the_launch_loop")
CALLS = 7


@kernel
def saxpy(a: T.f32, x: T.vf32, y: T.vf32) -> None:
    for i in items(y):
        y[i] = math.fma(a, x[i], y[i])


def serve(xs: Sequence[Vector[T.f32]], ys: Sequence[Vector[T.f32]], a: T.f32, size: int) -> None:
    """The loop: one `bind` before it, one pointer rewrite and one driver call per batch."""
    bound = krn.device().launcher(saxpy, Items(size)).bind(a, xs[0], ys[0])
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
    rng = np.random.default_rng(0)
    size = 1000
    a = 0.5
    x_hosts = [rng.standard_normal(size).astype(np.float32) for _ in range(5)]
    y_hosts = [rng.standard_normal(size).astype(np.float32) for _ in range(5)]
    xs = [krn.tensor(x) for x in x_hosts]
    ys = [krn.tensor(y, copy=True) for y in y_hosts]
    serve(xs, ys, T.f32(a), size)
    for x, y0, y in zip(x_hosts, y_hosts, ys, strict=True):
        np.testing.assert_array_equal(y.numpy(), 0.5 * x + y0)
    log.info("%s one bind and %d rebinds served %d batches of %d elements", level, len(xs) - 1, len(xs), size)

    x_host, y_host = x_hosts[0], y_hosts[0]
    x = xs[0]
    y_slow, y_fast, y_bound = (krn.tensor(y_host, copy=True) for _ in range(3))
    launcher = device.launcher(saxpy, Items(size))
    bound = launcher.bind(a, x, y_bound)
    cases = {
        "slow": lambda: saxpy(a, x, y_slow),
        "fast": lambda: launcher(a, x, y_fast),
        "bound": bound,
    }
    for (label, call), y in zip(cases.items(), (y_slow, y_fast, y_bound), strict=True):
        for _ in range(CALLS):
            call()
        np.testing.assert_array_equal(y.numpy(), repeated(x_host, y_host, CALLS))
        log.info("%s %-5s path: %d calls agree with NumPy", level, label, CALLS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
