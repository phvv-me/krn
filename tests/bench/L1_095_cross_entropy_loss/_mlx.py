"""KernelBench level 1, problem 95 in MLX: the mean cross entropy of each row's logits against its label, the label
floor(target times classes) as the torch version draws it: each row's log-sum-exp less its label's logit."""

import mlx.core as mx
import numpy as np
from kbench import setup


def cross_entropy(logits: mx.array, targets: mx.array) -> mx.array:
    classes = logits.shape[1]
    labels = mx.minimum(mx.floor(targets * classes).astype(mx.int32), classes - 1)
    picked = mx.take_along_axis(logits, labels[:, None], axis=1)[:, 0]
    out = mx.mean(mx.logsumexp(logits, axis=1) - picked).reshape(1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    logits, targets = (mx.array(v) for v in data.inputs)
    data.check(np.array(bench(cross_entropy)(logits, targets)))
