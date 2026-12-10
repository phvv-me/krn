"""Times forms of the leaderboard's 2D max pooling on a device, to read what its kernel pays for.

L1_042 pools a window of 4 at stride 1 and padding 1 over images of 512 by 512; board 11 reads krn at 4.75 to 4.86
times torch on the GH200's card at every size. Each form computes the same output for `channels` images:

- `folder`: the folder's kernel, its window an argument of four `T.i64`;
- `narrow`: the same with the four as `T.i32`;
- `sized`: the window's size a literal, its stride, padding and dilation arguments;
- `placed`: the size an argument, the other three literals;
- `literal`: the window written as literals, so the loops and the index arithmetic are constants;
- `inside`: `literal` over the outputs whose window lies inside the image, with no test of an index, then the edge;
- `flat64`, `flat32`, `flatfixed`: `literal` over the output as one axis, the image, row and column of an output
  divided out of its index in the kernel: by two `T.i64` arguments, as the compiler does for an items loop over three
  axes, by two `T.u32`, and by literals, which need no division;
- `separable`: the maximum along a row into a buffer, then down a column, 8 taps an output for 16.

Each line has the form, the least us a call over five batches and whether its output equals the folder's. Run from
a tree's root with `PYTHONPATH=src:.`; argv: the device kind, the channels, the calls a batch. With `KEEP=<folder>`
in the environment each form's first call keeps its kernels' IL after every pass, their IR and their PTX there."""

import logging
import os
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext

import numpy as np

import krn
from krn import T, Tensor, items, kernel, math
from krn.runtime.settings import configure

ARTIFACTS = ("ir", "steps", "source", "ptx")

logging.basicConfig(level=logging.INFO, format="%(message)s")
SIDE = 512
SIZE, STRIDE, PADDING, DILATION = 4, 1, 1, 1
OUT = (SIDE + 2 * PADDING - DILATION * (SIZE - 1) - 1) // STRIDE + 1


@kernel
def folder[E: T.fp](
    x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], size: T.i64, stride: T.i64, padding: T.i64, dilation: T.i64
) -> None:
    for n, r, c in items(y):
        found = -math.inf
        for u in range(size):
            for v in range(size):
                i = r * stride - padding + u * dilation
                j = c * stride - padding + v * dilation
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[n, r, c] = found.to(y.dtype)


@kernel
def narrow[E: T.fp](
    x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], size: T.i32, stride: T.i32, padding: T.i32, dilation: T.i32
) -> None:
    for n, r, c in items(y):
        found = -math.inf
        for u in range(size):
            for v in range(size):
                i = r * stride - padding + u * dilation
                j = c * stride - padding + v * dilation
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[n, r, c] = found.to(y.dtype)


@kernel
def sized[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], stride: T.i64, padding: T.i64, dilation: T.i64) -> None:
    for n, r, c in items(y):
        found = -math.inf
        for u in range(4):
            for v in range(4):
                i = r * stride - padding + u * dilation
                j = c * stride - padding + v * dilation
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[n, r, c] = found.to(y.dtype)


@kernel
def placed[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], size: T.i64) -> None:
    for n, r, c in items(y):
        found = -math.inf
        for u in range(size):
            for v in range(size):
                i = r - 1 + u
                j = c - 1 + v
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[n, r, c] = found.to(y.dtype)


@kernel
def literal[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]]) -> None:
    for n, r, c in items(y):
        found = -math.inf
        for u in range(4):
            for v in range(4):
                i = r - 1 + u
                j = c - 1 + v
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[n, r, c] = found.to(y.dtype)


@kernel
def inside[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]]) -> None:
    for n, r, c in items(y):
        found = -math.inf
        if r >= 1 and r + 2 < x.shape[1] and c >= 1 and c + 2 < x.shape[2]:
            for u in range(4):
                for v in range(4):
                    found = max(found, x[n, r - 1 + u, c - 1 + v].to(T.f32))
        else:
            for u in range(4):
                for v in range(4):
                    i = r - 1 + u
                    j = c - 1 + v
                    if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                        found = max(found, x[n, i, j].to(T.f32))
        y[n, r, c] = found.to(y.dtype)


@kernel
def flat64[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[1]], rows: T.i64, cols: T.i64) -> None:
    for k in items(y):
        n = k // (rows * cols)
        r = (k // cols) % rows
        c = k % cols
        found = -math.inf
        for u in range(4):
            for v in range(4):
                i = r - 1 + u
                j = c - 1 + v
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[k] = found.to(y.dtype)


@kernel
def flat32[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[1]], rows: T.u32, cols: T.u32) -> None:
    for k in items(y):
        at = k.to(T.u32)
        n = (at // (rows * cols)).to(T.i64)
        r = ((at // cols) % rows).to(T.i64)
        c = (at % cols).to(T.i64)
        found = -math.inf
        for u in range(4):
            for v in range(4):
                i = r - 1 + u
                j = c - 1 + v
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[k] = found.to(y.dtype)


@kernel
def flatfixed[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[1]]) -> None:
    for k in items(y):
        n = k // 261121
        r = (k // 511) % 511
        c = k % 511
        found = -math.inf
        for u in range(4):
            for v in range(4):
                i = r - 1 + u
                j = c - 1 + v
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = max(found, x[n, i, j].to(T.f32))
        y[k] = found.to(y.dtype)


@kernel
def along_rows[E: T.fp](x: Tensor[E, T.L[3]], held: Tensor[E, T.L[3]]) -> None:
    for n, r, c in items(held):
        found = -math.inf
        for v in range(4):
            j = c - 1 + v
            if j >= 0 and j < x.shape[2]:
                found = max(found, x[n, r, j].to(T.f32))
        held[n, r, c] = found.to(held.dtype)


@kernel
def down_columns[E: T.fp](held: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]]) -> None:
    for n, r, c in items(y):
        found = -math.inf
        for u in range(4):
            i = r - 1 + u
            if i >= 0 and i < held.shape[1]:
                found = max(found, held[n, i, c].to(T.f32))
        y[n, r, c] = found.to(y.dtype)


def timed(calls: int, device: krn.Device, launch: Callable[[], None]) -> float:
    """The least seconds a call of `launch` took over five batches of `calls`, each ended by a sync."""
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(calls):
            launch()
        device.sync()
        best = min(best, (time.perf_counter() - start) / calls)
    return best


def main() -> None:
    kind, channels, calls = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    device = next(each for each in krn.devices() if each.kind == kind)
    with device:
        values = np.random.default_rng(0).uniform(-1, 1, (channels, SIDE, SIDE)).astype(np.float32)
        x = krn.tensor(values, dtype=T.f32)
        y = krn.empty((channels, OUT, OUT), dtype=T.f32)
        held = krn.empty((channels, SIDE, OUT), dtype=T.f32)

        def separable() -> None:
            along_rows(x, held)
            down_columns(held, y)

        forms: dict[str, Callable[[], None]] = {
            "folder": lambda: folder(x, y, SIZE, STRIDE, PADDING, DILATION),
            "narrow": lambda: narrow(x, y, SIZE, STRIDE, PADDING, DILATION),
            "sized": lambda: sized(x, y, STRIDE, PADDING, DILATION),
            "placed": lambda: placed(x, y, SIZE),
            "literal": lambda: literal(x, y),
            "inside": lambda: inside(x, y),
            "flat64": lambda: flat64(x, y.reshape(-1), OUT, OUT),
            "flat32": lambda: flat32(x, y.reshape(-1), OUT, OUT),
            "flatfixed": lambda: flatfixed(x, y.reshape(-1)),
            "separable": separable,
        }
        expected = None
        kept = os.environ.get("KEEP")
        for name, launch in forms.items():
            with configure(**{"debug.keep": ARTIFACTS, "debug.dump_dir": kept}) if kept else nullcontext():
                launch()
            device.sync()
            found = y.numpy().copy()
            expected = found if expected is None else expected
            seconds = timed(calls, device, launch)
            logging.info("%s: %.1f us a call, equal %s", name, seconds * 1e6, bool(np.array_equal(found, expected)))


main()
