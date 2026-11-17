"""Reduce tile rows with `ein`: `a[rows, cols].ein("a [b] -> a", op=...)` reduces each row of a tile by sum, mean, max
or min.

The bracketed axis is the one the op reduces, and the unbracketed axis stays: a row block of a matrix becomes one value
per row. An op outside the four is refused by name when the kernel is captured.

Milestone: 1
Topics: tiles, index strings, reductions, named refusals
Needs: 540_tiles_einsum_beside_matmul_in_a_k_loop
"""

import logging

import numpy as np

import krn
from krn import block, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("185_language_reduce_tile_rows_with_ein")


@kernel
def row_sum(x: T.mf32, out: T.vf32) -> None:
    rows, cols = block.tile(4, 64)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="sum")


@kernel
def row_mean(x: T.mf32, out: T.vf32) -> None:
    rows, cols = block.tile(4, 64)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="mean")


@kernel
def row_max(x: T.mf32, out: T.vf32) -> None:
    rows, cols = block.tile(4, 64)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="max")


@kernel
def row_min(x: T.mf32, out: T.vf32) -> None:
    rows, cols = block.tile(4, 64)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="min")


@kernel
def row_prod(x: T.mf32, out: T.vf32) -> None:
    rows, cols = block.tile(4, 64)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="prod")


def main() -> None:
    x = np.random.default_rng(201).uniform(-2.0, 2.0, (8, 64)).astype(np.float32)
    wide = x.astype(np.float64)
    cases = (
        ("sum", row_sum, wide.sum(axis=1)),
        ("mean", row_mean, wide.mean(axis=1)),
        ("max", row_max, wide.max(axis=1)),
        ("min", row_min, wide.min(axis=1)),
    )
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        for label, fn, want in cases:
            out = krn.empty(8, dtype=T.f32, device=device)
            fn[device](krn.tensor(x, device=device), out)
            np.testing.assert_allclose(out.numpy(), want, rtol=1e-5, atol=1e-5, err_msg=f"{label} on {level}")
        log.info("%s sum, mean, max and min over each row of a 4 by 64 tile match numpy", level)
        try:
            row_prod[device](krn.tensor(x, device=device), krn.empty(8, dtype=T.f32, device=device))
        except CaptureError as error:
            log.info('%s op="prod" is refused by name: %s', level, str(error).split(": ", 1)[-1][:80])
        else:
            raise AssertionError(f'{level} op="prod" was not refused')


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
