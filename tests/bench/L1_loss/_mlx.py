"""KernelBench level 1, the losses in MLX, each from array arithmetic."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def mse(predictions: mx.array, targets: mx.array) -> mx.array:
    out = mx.mean(mx.square(predictions - targets)).reshape(1)
    mx.async_eval(out)
    return out


def cross_entropy(logits: mx.array, targets: mx.array) -> mx.array:
    classes = logits.shape[1]
    labels = mx.minimum(mx.floor(targets * classes).astype(mx.int32), classes - 1)
    picked = mx.take_along_axis(logits, labels[:, None], axis=1)[:, 0]
    out = mx.mean(mx.logsumexp(logits, axis=1) - picked).reshape(1)
    mx.async_eval(out)
    return out


def huber(predictions: mx.array, targets: mx.array) -> mx.array:
    diff = mx.abs(predictions - targets)
    out = mx.mean(mx.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)).reshape(1)
    mx.async_eval(out)
    return out


def kl_batchmean(predictions: mx.array, targets: mx.array) -> mx.array:
    terms = mx.where(targets > 0, targets * (mx.log(targets) - mx.log(predictions)), 0.0)
    out = (mx.sum(terms) / predictions.shape[0]).reshape(1)
    mx.async_eval(out)
    return out


MARGIN = 1.0


EPS = 1e-6


def triplet(anchor: mx.array, positive: mx.array, negative: mx.array) -> mx.array:
    near = mx.sqrt(mx.sum(mx.square(anchor - positive + EPS), axis=1))
    far = mx.sqrt(mx.sum(mx.square(anchor - negative + EPS), axis=1))
    out = mx.mean(mx.maximum(near - far + MARGIN, 0.0)).reshape(1)
    mx.async_eval(out)
    return out


def hinge(predictions: mx.array, targets: mx.array) -> mx.array:
    out = mx.mean(mx.maximum(1.0 - predictions * targets, 0.0)).reshape(1)
    mx.async_eval(out)
    return out


VERSIONS = {
    "L1_094_mse_loss": mse,
    "L1_095_cross_entropy_loss": cross_entropy,
    "L1_096_huber_loss": huber,
    "L1_098_kl_div_loss": kl_batchmean,
    "L1_099_triplet_margin_loss": triplet,
    "L1_100_hinge_loss": hinge,
}


@setup
def check(data, bench):
    scaled = data.params["loss"] == "kl_div"
    held = (hold(x / x.sum(axis=1, keepdims=True) if scaled else x) for x in data.inputs)
    data.check(to_numpy(bench(VERSIONS[data.problem])(*held)))
