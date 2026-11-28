"""KernelBench level 1, the losses in NumPy, each from array arithmetic."""

import numpy as np
from kbench import setup


def mse(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    difference = predictions - targets
    return np.array([np.mean(difference * difference)], dtype=np.float32)


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    labels = np.minimum(np.floor(targets * logits.shape[1]).astype(np.int64), logits.shape[1] - 1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=1))
    picked = shifted[np.arange(logits.shape[0]), labels]
    return np.array([np.mean(logsumexp - picked)], dtype=np.float32)


def huber(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    d = np.abs(predictions - targets)
    return np.array([np.mean(np.where(d < 1, np.float32(0.5) * d * d, d - np.float32(0.5)))], dtype=np.float32)


def kl_batchmean(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    p = predictions / predictions.sum(axis=1, keepdims=True)
    t = targets / targets.sum(axis=1, keepdims=True)
    return np.array([np.sum(t * (np.log(t) - np.log(p))) / p.shape[0]], dtype=np.float32)


MARGIN, EPS = np.float32(1.0), np.float32(1e-6)


def triplet(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    d_positive = np.sqrt(np.sum((anchor - positive + EPS) ** 2, axis=1))
    d_negative = np.sqrt(np.sum((anchor - negative + EPS) ** 2, axis=1))
    return np.array([np.mean(np.maximum(d_positive - d_negative + MARGIN, np.float32(0)))], dtype=np.float32)


def hinge(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.array([np.mean(np.maximum(np.float32(0), np.float32(1) - predictions * targets))], dtype=np.float32)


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
    data.check(bench(VERSIONS[data.problem])(*data.inputs))
