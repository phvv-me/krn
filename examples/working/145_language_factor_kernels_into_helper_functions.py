"""Helper functions in kernels: a generator inside `enumerate`, and closures that see their scope

A helper is a `@kernel` function that capture inlines where it is called, or a generator such as `neighbors` below,
which capture expands inside the `for` loop consuming it, with `enumerate` counting beside it. A local `def` or a
`lambda` is a helper too: it reads the enclosing scope where it is called, so `closures` below sees each value its
variables hold at that call.

Milestone: 1
Topics: helper functions, local functions and closures, lambdas, generators, enumerate
Needs: 135_language_fold_and_zip_with_python_vocabulary
"""

import logging
from collections.abc import Iterator

import numpy as np

import krn
from krn import items, kernel, math
from krn import types as T

log = logging.getLogger("145_language_factor_kernels_into_helper_functions")


@kernel
def neighbors(x: T.vf32, i: T.u32, width: T.u32) -> Iterator[tuple[T.Idx, T.f32]]:
    """The (offset, value) pairs of `width` neighbors from `i`: a loop that iterates a generator inlines its body."""
    for k in range(width):
        yield k, x[i + k]


@kernel
def numbered(x: T.vf32, count: T.u32, width: T.u32, out: T.mf32) -> None:
    """`enumerate` counts beside any loop, here the generator above, and takes a start like Python's."""
    for i in items(count):
        for n, (k, v) in enumerate(neighbors(x, i.to(T.u32), width), 1):
            out[i, k] = v * T.f32(n)


def apply(f, v: T.f32) -> T.f32:
    """Calls `f` on one value, so a lambda passed here runs where `f(v)` is written."""
    return f(v)


@kernel
def closures(x: T.vf32, before: T.vf32, after: T.vf32) -> None:
    """`add` reads the runtime `shift` and the `scale` in force at each call, and the lambda given to `apply` closes
    over `shift` too: rebinding `scale` after the first loop changes what the second loop computes."""
    shift = x[0]
    scale = 2.0

    def add(v):
        return math.fma(v, scale, shift)

    for i in items(x):
        before[i] = apply(lambda w: add(w) - shift, x[i])
    scale = 3.0
    for i in items(x):
        after[i] = add(x[i])


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(61)

    values = rng.standard_normal(320).astype(np.float32)
    windows = np.zeros((300, 5), np.float32)
    numbered(values, 300, 5, windows)
    expected = np.stack([values[i : i + 5] * np.arange(1, 6) for i in range(300)])
    np.testing.assert_allclose(windows, expected, rtol=1e-6, atol=1e-6)
    log.info("%s %-14s agrees with numpy: a generator inside enumerate", level, "enumerate")

    x_host = rng.standard_normal(300).astype(np.float32)
    before, after = np.zeros(300, np.float32), np.zeros(300, np.float32)
    closures(x_host, before, after)
    np.testing.assert_allclose(before, 2 * x_host, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(after, 3 * x_host + x_host[0], rtol=1e-6, atol=1e-6)
    log.info("%s %-14s agrees with numpy: before the rebind, then after it", level, "closures")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
