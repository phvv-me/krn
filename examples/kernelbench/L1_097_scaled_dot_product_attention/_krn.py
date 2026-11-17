"""KernelBench level 1, problem 97 in krn: attention in three launches on one stream, with the score matrix
materialized. The first makes each scaled score q_i . k_j, one item per score; the second takes a softmax over each
score row, one item per row; the third takes each output element as the weighted sum of the values. The fused tiled form
is the speed phase.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel, math


@kernel
def scores(q: Tensor[T.f32, T.L[4]], k: Tensor[T.f32, T.L[4]], s: Tensor[T.f32, T.L[4]], scale: T.f32) -> None:
    for b, h, i, j in items(s.shape[0], s.shape[1], s.shape[2], s.shape[3]):
        acc = T.f32(0)
        for e in range(q.shape[3]):
            acc = acc + q[b, h, i, e] * k[b, h, j, e]
        s[b, h, i, j] = acc * scale


@kernel
def softmax_rows(s: Tensor[T.f32, T.L[4]], p: Tensor[T.f32, T.L[4]]) -> None:
    for b, h, i in items(s.shape[0], s.shape[1], s.shape[2]):
        peak = s[b, h, i, 0]
        for j in range(s.shape[3]):
            peak = max(peak, s[b, h, i, j])
        total = T.f32(0)
        for j in range(s.shape[3]):
            total = total + math.exp(s[b, h, i, j] - peak)
        for j in range(s.shape[3]):
            p[b, h, i, j] = math.exp(s[b, h, i, j] - peak) / total


@kernel
def weighted_values(p: Tensor[T.f32, T.L[4]], v: Tensor[T.f32, T.L[4]], out: Tensor[T.f32, T.L[4]]) -> None:
    for b, h, i, e in items(out.shape[0], out.shape[1], out.shape[2], out.shape[3]):
        acc = T.f32(0)
        for j in range(p.shape[3]):
            acc = acc + p[b, h, i, j] * v[b, h, j, e]
        out[b, h, i, e] = acc


@setup
def check(data, bench, device):
    q, k, v = data.inputs
    batch, heads, seq, emb = q.shape
    qd, kd, vd = krn.tensor(q, device=device), krn.tensor(k, device=device), krn.tensor(v, device=device)
    s = krn.empty((batch, heads, seq, seq), dtype=T.f32, device=device)
    p = krn.empty((batch, heads, seq, seq), dtype=T.f32, device=device)
    out = krn.empty((batch, heads, seq, emb), dtype=T.f32, device=device)
    bench(scores)(qd, kd, s, T.f32(1.0 / np.sqrt(emb)))
    softmax_rows(s, p)
    weighted_values(p, vd, out)
    data.check(out.numpy())
