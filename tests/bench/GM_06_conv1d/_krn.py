"""GPU MODE problem 6 in krn: one item per output, which sums its taps in a loop over the filter."""

from kbench import setup

import krn
from krn import Items, T, Vector, items, kernel
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def conv1d[E: T.fp](x: Vector[E], w: Vector[E], out: Vector[E]) -> None:
    for i in items(out):
        acc = T.f32(0)
        for k in range(w.shape[0]):
            acc += x[i + k].to(T.f32) * w[k].to(T.f32)
        out[i] = acc.to(out.dtype)


@setup
def check(data, bench, device):
    (x, w), unpack = place_inputs(data, device)
    out = krn.empty(max(0, x.shape[0] - w.shape[0] + 1), dtype=x.dtype, device=device)
    if out.shape[0]:
        measure(bench, unpack, conv1d, x, w, out, launch=Items(out.shape[0]))
    data.check(out.numpy())
