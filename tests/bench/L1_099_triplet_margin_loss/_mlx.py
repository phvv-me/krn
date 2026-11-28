"""KernelBench level 1, problem 99 in MLX: the triplet margin loss with margin 1, the mean over rows of
max(d(a, p) - d(a, n) + 1, 0), each distance the Euclidean norm of the difference plus 1e-6 as torch computes it."""

import mlx.core as mx
import numpy as np
from kbench import setup

MARGIN = 1.0
EPS = 1e-6


def triplet(anchor: mx.array, positive: mx.array, negative: mx.array) -> mx.array:
    near = mx.sqrt(mx.sum(mx.square(anchor - positive + EPS), axis=1))
    far = mx.sqrt(mx.sum(mx.square(anchor - negative + EPS), axis=1))
    out = mx.mean(mx.maximum(near - far + MARGIN, 0.0)).reshape(1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    anchor, positive, negative = (mx.array(x) for x in data.inputs)
    data.check(np.array(bench(triplet)(anchor, positive, negative)))
