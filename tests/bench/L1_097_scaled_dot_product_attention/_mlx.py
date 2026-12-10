"""KernelBench level 1, problem 97 in MLX: softmax(Q K^T / sqrt(d)) V for each batch and head, the fused
`mx.fast.scaled_dot_product_attention`."""

import math

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def attention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(q.shape[-1]))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    q, k, v = (hold(x) for x in data.inputs)
    data.check(to_numpy(bench(attention)(q, k, v)))
