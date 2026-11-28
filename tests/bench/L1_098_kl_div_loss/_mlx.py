"""KernelBench level 1, problem 98 in MLX: KL divergence of the targets from the predictions, batch mean: the sum of
t (log t - log p) over every element over the rows, a zero target adding nothing. Both are normalized to rows of sum
one outside the timed call, as the torch version does."""

import mlx.core as mx
import numpy as np
from kbench import setup


def kl_batchmean(predictions: mx.array, targets: mx.array) -> mx.array:
    terms = mx.where(targets > 0, targets * (mx.log(targets) - mx.log(predictions)), 0.0)
    out = (mx.sum(terms) / predictions.shape[0]).reshape(1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    predictions, targets = (mx.array(x / x.sum(axis=1, keepdims=True)) for x in data.inputs)
    data.check(np.array(bench(kl_batchmean)(predictions, targets)))
