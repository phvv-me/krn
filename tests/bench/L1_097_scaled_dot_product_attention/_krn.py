"""KernelBench level 1, problem 97 in krn: attention in three launches on one stream, with the score matrix
materialized. The first makes each scaled score q_i . k_j, one item per score; the second is the softmax of each score
row, the family kernel `normalize_rows` of problem 23 on the scores viewed as one row per query; the third takes each
output element as the weighted sum of the values. The fused tiled form is the speed phase.
"""

from kbench import setup

import krn
from krn import T, Tensor, items, kernel, math
from krn.la.lines import normalize_rows, quotient, total

ACC = T.f32


@kernel
def scores(q: Tensor[T.f32, T.L[4]], k: Tensor[T.f32, T.L[4]], s: Tensor[T.f32, T.L[4]], scale: T.f32) -> None:
    for b, h, i, j in items(s.shape[0], s.shape[1], s.shape[2], s.shape[3]):
        acc = 0.0
        for e in range(q.shape[3]):
            acc = acc + q[b, h, i, e] * k[b, h, j, e]
        s[b, h, i, j] = acc * scale


@kernel
def weighted_values(p: Tensor[T.f32, T.L[4]], v: Tensor[T.f32, T.L[4]], out: Tensor[T.f32, T.L[4]]) -> None:
    for b, h, i, e in items(out.shape[0], out.shape[1], out.shape[2], out.shape[3]):
        acc = 0.0
        for j in range(p.shape[3]):
            acc = acc + p[b, h, i, j] * v[b, h, j, e]
        out[b, h, i, e] = acc


def attention(q, k, v, s, p, out, scale):
    seq = s.shape[3]
    scores(q, k, s, scale)
    normalize_rows(
        s.reshape(-1, seq), p.reshape(-1, seq), acc=ACC, center=math.amax, by=math.exp, reduce=total, then=quotient
    )
    weighted_values(p, v, out)


@setup
def check(data, bench, device):
    q, k, v = data.inputs
    batch, heads, seq, emb = q.shape
    qd, kd, vd = krn.tensor(q, device=device), krn.tensor(k, device=device), krn.tensor(v, device=device)
    s = krn.empty((batch, heads, seq, seq), dtype=T.f32, device=device)
    p = krn.empty((batch, heads, seq, seq), dtype=T.f32, device=device)
    out = krn.empty((batch, heads, seq, emb), dtype=T.f32, device=device)
    bench(attention)(qd, kd, vd, s, p, out, emb**-0.5)
    data.check(out.numpy())
