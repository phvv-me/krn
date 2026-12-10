"""KernelBench level 1, the losses, in float64, each as a one-element array."""

import numpy as np


def mse(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean of the squared differences in float64, as a one-element array: the loss is a scalar."""
    difference = predictions.astype(np.float64) - targets.astype(np.float64)
    return np.array([np.mean(difference * difference)])


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean over rows of logsumexp(x) minus x at the row's class, in float64, as a one-element array. The class of a
    row is floor(u times the number of classes), clipped to the last class."""
    x = logits.astype(np.float64)
    labels = np.minimum(np.floor(targets.astype(np.float64) * x.shape[1]).astype(np.int64), x.shape[1] - 1)
    shifted = x - x.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=1))
    picked = shifted[np.arange(x.shape[0]), labels]
    return np.array([np.mean(logsumexp - picked)])


def huber(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean of 0.5 d^2 below one and |d| - 0.5 at or above it, in float64, as a one-element array."""
    d = np.abs(predictions.astype(np.float64) - targets.astype(np.float64))
    return np.array([np.mean(np.where(d < 1.0, 0.5 * d * d, d - 0.5))])


def _distributions(x: np.ndarray) -> np.ndarray:
    """Each row scaled to sum to one, in float64."""
    v = x.astype(np.float64)
    return v / v.sum(axis=1, keepdims=True)


def kl_div(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The sum of t (log t - log p) over every entry, divided by the batch size, as a one-element array."""
    p, t = _distributions(predictions), _distributions(targets)
    return np.array([np.sum(t * (np.log(t) - np.log(p))) / p.shape[0]])


MARGIN, EPS = 1.0, 1e-6


def triplet_margin(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """The mean over rows of max(0, d(a, p) - d(a, n) + margin), with d the Euclidean norm of (x - y + eps),
    in float64."""
    a, p, n = (x.astype(np.float64) for x in (anchor, positive, negative))
    d_positive = np.sqrt(np.sum((a - p + EPS) ** 2, axis=1))
    d_negative = np.sqrt(np.sum((a - n + EPS) ** 2, axis=1))
    return np.array([np.mean(np.maximum(d_positive - d_negative + MARGIN, 0.0))])


def hinge(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean of max(0, 1 - p t) in float64, as a one-element array."""
    return np.array([np.mean(np.maximum(0.0, 1.0 - predictions.astype(np.float64) * targets.astype(np.float64)))])


REFERENCES = {
    "mse": mse,
    "cross_entropy": cross_entropy,
    "huber": huber,
    "kl_div": kl_div,
    "triplet_margin": triplet_margin,
    "hinge": hinge,
}


def reference(*inputs: np.ndarray, loss: str) -> np.ndarray:
    return REFERENCES[loss](*inputs)


def prepare(dtype, inputs, *, loss):
    from tests.bench.common.py.block_operands import prepare_decoded

    return prepare_decoded(dtype, inputs, 1)
