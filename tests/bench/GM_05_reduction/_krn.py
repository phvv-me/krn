"""GPU MODE problem 5 in krn: the sum of a float32 vector as one declared reduction of the whole vector, which the
compiler cuts into chunks, a block each, and folds the chunks' partials in a second launch."""

from kbench import setup

import krn
from krn import T, Vector, kernel


@kernel
def total(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x[:].sum()


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = krn.empty(1, dtype=T.f32, device=device)
    bench(total[device])(krn.tensor(x, device=device), out)
    data.check(out.numpy())
