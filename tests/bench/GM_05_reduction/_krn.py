"""GPU MODE problem 5 in krn: the sum of a float32 vector as one declared reduction of the whole vector, which the
compiler cuts into chunks, a block each, and folds the chunks' partials in a second launch."""

from kbench import setup

import krn
from krn import T, Vector, kernel
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def total[E: T.fp](x: Vector[E], out: Vector[E]) -> None:
    out[0] = x[:].to(T.f32).sum().to(out.dtype)


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    out = krn.empty(1, dtype=x.dtype, device=device)
    measure(bench, unpack, total, x, out)
    data.check(out.numpy())
