"""GPU MODE problem 1 in krn: one item per element, written to an out-parameter."""

from kbench import setup

import krn
from krn import T, Vector, items, kernel
from tests.bench.common.py.block_operands import scaled_value


@kernel
def vector_add[E: T.fp](a: Vector[E], b: Vector[E], out: Vector[E]) -> None:
    for i in items(a):
        out[i] = a[i].to(T.f32) + b[i].to(T.f32)


@kernel
def scaled_add(
    a: T.vu8,
    sa: Vector[T.Scalar],
    b: T.vu8,
    sb: Vector[T.Scalar],
    table: T.vf32,
    out: T.vf32,
    bits: int,
    width: int,
    ta: T.f32,
    tb: T.f32,
) -> None:
    for i in items(out):
        left = scaled_value(a, sa, table, i, bits, width, ta)
        right = scaled_value(b, sb, table, i, bits, width, tb)
        out[i] = left + right


@setup
def check(data, bench, device):
    if data.encoded:
        a, b = data.encoded
        buffers = [krn.tensor(x, device=device) for x in (a.codes, a.scales, b.codes, b.scales, a.table)]
        out = krn.empty(data.sizes["n"], dtype=T.f32, device=device)
        bench(scaled_add)(*buffers, out, a.bits, a.block, float(a.tensor_scale), float(b.tensor_scale))
        data.check(out.numpy())
        return
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty(a.shape[0], dtype=a.dtype, device=device)
    bench(vector_add)(a, b, out)
    data.check(out.numpy())
