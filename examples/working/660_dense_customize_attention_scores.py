"""Flexible attention: a score callback and a mask callback are kernel arguments, and their partials bind the data

The attention kernel takes two functions as arguments: `score_mod` rewrites each score, and `mask_mod` decides which
keys a query may read. Each function is compiled into the kernel where it is called, so the score and the mask cost
nothing extra at run time. The data they read, the bias per key and the document of each row, reaches the callbacks
through `functools.partial`: a tensor the partial binds is a runtime operand, so changing its values reuses the
compiled kernel, while the functions themselves choose the code. Masked keys never evaluate the score callback, and a
row always keeps its own key, so the softmax is defined.

The first case has zero queries and keys, so each score is the bias: with bias [0, ln 3, 0] and documents [4, 4, 9],
rows 0 and 1 share document 4, so they weight keys 0 and 1 by 0.25 and 0.75 and give 0.25 * 2 + 0.75 * 6 = 5, and row 2
reads only itself,
which is 100. The second case has random scores, a random bias and three documents, checked against a float64 NumPy
attention.

This is a serial loop over rows and keys, the mathematical definition and not a performance claim.

Milestone: 13
Topics: kernel arguments, callbacks, partial, masks, attention
Needs: 650_dense_compute_flash_attention
"""

import functools
import logging
import math

import numpy as np

import krn
from krn import Kernel, Matrix, items, kernel
from krn import math as kmath
from krn import types as T

LOWEST = -1.0e30  # below every score yet finite, so a row's maximum minus it is never NaN

log = logging.getLogger("660_dense_customize_attention_scores")


@kernel
def dot(q: Matrix[T.f32], k: Matrix[T.f32], row: T.i64, key: int, dims: T.i64):
    total = 0.0
    for j in range(dims):
        total += q[row, j] * k[key, j]
    return total


@kernel
def bias_score(score: T.f32, row: T.i64, key: T.i64, bias):
    """The score plus the bias of its key; `bias` is a NumPy array that the partial binds, so its
    type is its argument's."""
    return score + bias[key]


@kernel
def same_document(row: T.i64, key: T.i64, documents):
    """Whether two rows belong to the same document, which masks out every other key."""
    return documents[row] == documents[key]


@kernel
def attention(
    q: Matrix[T.f32],
    k: Matrix[T.f32],
    v: Matrix[T.f32],
    scale: T.f32,
    score_mod: Kernel[[T.f32, T.i64, T.i64], T.f32],
    mask_mod: Kernel[[T.i64, T.i64], T.u1],
    out: Matrix[T.f32],
) -> None:
    dims = T.i64(q.shape[1])
    for row in items(q.shape[0]):
        high = LOWEST
        for key in range(k.shape[0]):
            if mask_mod(row, key):
                high = max(high, score_mod(dot(q, k, row, key, dims) * scale, row, key))
        total = 0.0
        for key in range(k.shape[0]):
            if mask_mod(row, key):
                total += kmath.exp(score_mod(dot(q, k, row, key, dims) * scale, row, key) - high)
        for c in range(v.shape[1]):
            acc = 0.0
            for key in range(k.shape[0]):
                if mask_mod(row, key):
                    weight = kmath.exp(score_mod(dot(q, k, row, key, dims) * scale, row, key) - high)
                    acc += weight * v[key, c]
            out[row, c] = acc / total


def reference(q: np.ndarray, k: np.ndarray, v: np.ndarray, bias: np.ndarray, documents: np.ndarray) -> np.ndarray:
    """Each row's softmax over the keys of its own document, with the bias added to every score, in float64."""
    scores = q.astype(np.float64) @ k.astype(np.float64).T / math.sqrt(q.shape[1]) + bias.astype(np.float64)
    allowed = documents[:, None] == documents[None, :]
    scores = np.where(allowed, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ v.astype(np.float64)


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    q = np.zeros((3, 2), np.float32)
    k = np.zeros((3, 2), np.float32)
    v = np.array([[2], [6], [100]], np.float32)
    bias = np.array([0, math.log(3), 0], np.float32)
    documents = np.array([4, 4, 9], np.uint32)
    out = np.zeros((3, 1), np.float32)
    attention(
        q,
        k,
        v,
        1.0,
        functools.partial(bias_score, bias=bias),
        functools.partial(same_document, documents=documents),
        out,
    )
    np.testing.assert_allclose(out, [[5], [5], [100]], rtol=1e-5)

    rng = np.random.default_rng(0)
    rows = 8
    q, k = (rng.standard_normal((rows, 4)).astype(np.float32) for _ in range(2))
    v = rng.standard_normal((rows, 3)).astype(np.float32)
    bias = rng.standard_normal(rows).astype(np.float32)
    documents = rng.integers(0, 3, rows).astype(np.uint32)
    out = np.zeros((rows, 3), np.float32)
    attention(
        q,
        k,
        v,
        1 / math.sqrt(4),
        functools.partial(bias_score, bias=bias),
        functools.partial(same_document, documents=documents),
        out,
    )
    np.testing.assert_allclose(out, reference(q, k, v, bias, documents), rtol=1e-4, atol=1e-5)
    log.info("%s attention with a score and a mask callback agrees with the closed form and with numpy", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
