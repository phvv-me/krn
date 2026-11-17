"""Helper functions in kernels: itertools and generators over each matrix row, and closures that see their scope

A helper is a `@kernel` function that capture inlines where it is called, or a generator that capture expands inside
the `for` loop consuming it. `krn.itertools` brings `pairwise`, `windowed` and `groupby` over a flat vector, and a row
of a matrix is the slice `start:stop` of the flat data: `for r in items(rows)` gives each thread one row, and the
helper walks that row's slice. A user generator such as `neighbors` below is expanded the same way, and `enumerate`
counts beside it. A local `def` or a `lambda` is a helper too: it reads the enclosing scope where it is called, so
`closures` below sees each value its variables hold at that call.

Milestone: 1
Topics: helper functions, local functions and closures, lambdas, itertools, generators, enumerate
Needs: 135_language_fold_and_zip_with_python_vocabulary
"""

import itertools
import logging
from collections.abc import Iterator

import numpy as np

import krn
from krn import items, kernel, math
from krn import types as T
from krn.itertools import groupby, pairwise, windowed

log = logging.getLogger("145_language_factor_kernels_into_helper_functions")


@kernel
def count_rises(flat: T.vf32, width: T.u32, out: T.vu32) -> None:
    """Per row, how many steps go up: `pairwise` yields each element with its successor inside the row's slice."""
    for r in items(out.shape[0]):
        base = r.to(T.u32) * width
        rises = T.u32(0)
        for a, b in pairwise(flat, base, base + width):
            if b > a:
                rises += 1
        out[r] = rises


@kernel
def run_lengths(keys: T.vu32, width: T.u32, out: T.mu32) -> None:
    """Per row, the lengths of the runs of equal adjacent keys: `groupby` yields (key, start, stop) in the row."""
    for r in items(out.shape[0]):
        base = r.to(T.u32) * width
        for run, (_, lo, hi) in enumerate(groupby(keys, base, base + width)):
            out[r, run] = T.u32(hi) - T.u32(lo)


@kernel
def moving_average(flat: T.vf32, width: T.u32, out: T.mf32) -> None:
    """Per row, the mean of every full window of three elements."""
    for r in items(out.shape[0]):
        base = r.to(T.u32) * width
        for i, (a, b, c) in enumerate(windowed(flat, base, base + width, 3)):
            out[r, i] = (a + b + c) / 3.0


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
    scale = T.f32(2.0)

    def add(v):
        return math.fma(v, scale, shift)

    for i in items(x.shape[0]):
        before[i] = apply(lambda w: add(w) - shift, x[i])
    scale = T.f32(3.0)
    for i in items(x.shape[0]):
        after[i] = add(x[i])


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(61)

    rows, width = 300, 10
    grid_values = rng.standard_normal((rows, width)).astype(np.float32)
    rises = np.zeros(rows, np.uint32)
    count_rises[device](grid_values.ravel(), width, rises)
    np.testing.assert_array_equal(rises, np.sum(np.diff(grid_values, axis=1) > 0, axis=1))
    log.info("%s %-14s agrees with numpy on %d rows", level, "pairwise", rows)

    keys = rng.integers(0, 3, (rows, width)).astype(np.uint32)
    lengths = np.zeros((rows, width), np.uint32)
    run_lengths[device](keys.ravel(), width, lengths)
    for row, got in zip(keys.tolist(), lengths, strict=True):
        runs = [len(list(group)) for _, group in itertools.groupby(row)]
        assert got[: len(runs)].tolist() == runs and not got[len(runs) :].any(), (row, got)
    log.info("%s %-14s agrees with itertools on every row", level, "groupby")

    averages = np.zeros((rows, width - 2), np.float32)
    moving_average[device](grid_values.ravel(), width, averages)
    windows = np.lib.stride_tricks.sliding_window_view(grid_values, 3, axis=1)
    np.testing.assert_allclose(averages, windows.mean(axis=2), rtol=1e-6, atol=1e-6)
    log.info("%s %-14s agrees with numpy on every row", level, "windowed")

    values = rng.standard_normal(320).astype(np.float32)
    windows = np.zeros((300, 5), np.float32)
    numbered[device](values, 300, 5, windows)
    expected = np.stack([values[i : i + 5] * np.arange(1, 6) for i in range(300)])
    np.testing.assert_allclose(windows, expected, rtol=1e-6, atol=1e-6)
    log.info("%s %-14s agrees with numpy: a generator inside enumerate", level, "enumerate")

    x_host = rng.standard_normal(300).astype(np.float32)
    before, after = np.zeros(300, np.float32), np.zeros(300, np.float32)
    closures[device](x_host, before, after)
    np.testing.assert_allclose(before, 2 * x_host, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(after, 3 * x_host + x_host[0], rtol=1e-6, atol=1e-6)
    log.info("%s %-14s agrees with numpy: before the rebind, then after it", level, "closures")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
