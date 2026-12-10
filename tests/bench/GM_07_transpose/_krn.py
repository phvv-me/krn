"""GPU MODE problem 7 in krn: a block owns a 64 by 64 tile of the output, which is the transposed tile of the input, so
both the reads and the writes run along rows of memory."""

from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def transpose[E: T.fp](x: Matrix[E], out: Matrix[E]) -> None:
    rows, cols = block.tile(64, 64)
    out[rows, cols] = x[cols, rows].transpose()


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    out = krn.empty((x.shape[1], x.shape[0]), dtype=x.dtype, device=device)
    measure(bench, unpack, transpose, x, out, launch=Tiles(out.shape, (64, 64)))
    data.check(out.numpy())
