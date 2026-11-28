"""Correctness folder N3 in krn: float32 row sums of the tile sum over each row, under reproducibility "repeatable".
Three launches must repeat the same bits, and the sums must lie within the float32 bound of the float64 sums of
common.py. Every device krn lists runs the row sum today, the CPU included: its tile sum needs no warp collective,
and the refusal of warp.sum on the CPU's one-lane warp does not apply to it. A device that refuses the row sum fails
this item rather than skipping it."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, Reproducibility, Tiles, block, configure, kernel, zeros
from krn import types as T

TILE = (1, 64)  # one block per row, wide enough for every row of up to 64 columns
LAUNCHES = 3


@kernel
def row_sums(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 64)
    total = zeros(1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def _row_sums(x, out, device):
    with configure(reproducibility=Reproducibility.REPEATABLE):
        row_sums[device](x, out, launch=Tiles(x.shape, TILE))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    source = krn.tensor(x, device=device)
    outs = [krn.empty((x.shape[0], 1), dtype=T.f32, device=device) for _ in range(LAUNCHES)]
    bench(_row_sums)(source, outs[0], device)  # the first launch is the timed call, as it is in every competitor
    for out in outs[1:]:
        _row_sums(source, out, device)
    runs = [out.numpy() for out in outs]
    for run in runs[1:]:
        np.testing.assert_array_equal(
            run.view(np.uint32), runs[0].view(np.uint32), err_msg=f"repeated bits on {device}"
        )
    data.check(runs[0].astype(np.float64))
