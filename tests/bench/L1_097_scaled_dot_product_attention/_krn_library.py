"""KernelBench level 1, problem 97 in krn as library calls: the scores are one product of stacks, `lib.matmul` of the
queries by the keys held transposed, scaled by a kernel; their softmax is `krn.la.softmax` of each row; and the output
is a second product of stacks, with the values. A product of stacks runs on an NVIDIA device; the written kernels are
in `_krn.py`."""

import pytest
from kbench import setup

import krn
from krn import T, Tensor, items, kernel, lib
from krn.facts.targets import NV
from krn.la import softmax


@kernel
def scale(s: Tensor[T.f32, T.L[4]], factor: T.f32) -> None:
    for b, h, i, j in items(s.shape[0], s.shape[1], s.shape[2], s.shape[3]):
        s[b, h, i, j] = s[b, h, i, j] * factor


def attention(q, keys, v, scores, out, factor):
    lib.matmul(q, keys, out=scores)
    scale(scores, factor)
    lib.matmul(softmax(scores), v, out=out)


@setup
def check(data, bench, device):
    if not isinstance(device.target, NV):
        pytest.skip("unsupported: a product of stacks is cuBLAS's strided batch; `_krn.py` holds the written kernels")
    q, k, v = (krn.tensor(x, device=device) for x in data.inputs)
    batch, heads, seq, emb = q.shape
    scores = krn.empty((batch, heads, seq, seq), dtype=T.f32, device=device)
    out = krn.empty((batch, heads, seq, emb), dtype=T.f32, device=device)
    bench(attention)(q, k.transpose(0, 1, 3, 2), v, scores, out, emb**-0.5)
    data.check(out.numpy())
