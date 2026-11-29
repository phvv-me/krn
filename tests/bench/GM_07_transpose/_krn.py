"""GPU MODE problem 7 in krn: a block owns a 64 by 64 tile of the output, which is the transposed tile of the input, so
both the reads and the writes run along rows of memory."""

from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel


@kernel
def transpose(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(64, 64)
    out[rows, cols] = x[cols, rows].transpose()


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = krn.empty((x.shape[1], x.shape[0]), dtype=T.f32, device=device)
    bench(transpose)(krn.tensor(x, device=device), out, launch=Tiles(out.shape, (64, 64)))
    data.check(out.numpy())
