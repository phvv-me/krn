"""Compose document masks and score callbacks inside online attention.

Milestone: 13
Topics: kernel arguments, callbacks, partial, masks, attention
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging
import math
from functools import partial

import numpy as np

import krn
from krn import T, kernel, nn

log = logging.getLogger("660_dense_customize_attention_scores")


@kernel
def same_document(b: T.i64, h: T.i64, row: T.i64, key: T.i64, documents: T.vu32) -> bool:
    return documents[row] == documents[key]


@kernel
def add_bias(score: T.f32, b: T.i64, h: T.i64, row: T.i64, key: T.i64, bias: T.vf32) -> T.f32:
    return score + bias[key]


@kernel
def soften(score: T.f32, b: T.i64, h: T.i64, row: T.i64, key: T.i64, bias: T.vf32) -> T.f32:
    return add_bias(score, b, h, row, key, bias) * 0.5 + (1.0 if row == key else 0.0)


def _reference(scores, allowed, values):
    scores = np.where(allowed, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ values.astype(np.float64)


def _closed_form(device):
    zeros = krn.tensor(np.zeros((3, 2), np.float32), device=device)
    values = krn.tensor(np.array([[2], [6], [100]], np.float32), device=device)
    bias = krn.tensor(np.array([0, math.log(3), 0], np.float32), device=device)
    keep = partial(same_document, documents=np.array([4, 4, 9], np.uint32))
    out = nn.attn(zeros, zeros, values, score_mod=partial(add_bias, bias=bias), mask=keep)
    np.testing.assert_allclose(out.numpy(), [[5], [5], [100]], rtol=1e-5)


def main() -> None:
    device = krn.device()
    _closed_form(device)
    rng = np.random.default_rng(0)
    q, k = (rng.standard_normal((8, 4)).astype(np.float32) for _ in range(2))
    values = rng.standard_normal((8, 3)).astype(np.float32)
    bias = rng.standard_normal(8).astype(np.float32)
    documents = rng.integers(0, 3, 8, dtype=np.uint32)
    inputs = tuple(krn.tensor(x, device=device) for x in (q, k, values))
    table = krn.tensor(bias, device=device)
    keep = partial(same_document, documents=krn.tensor(documents, device=device))
    scores = q.astype(np.float64) @ k.astype(np.float64).T / math.sqrt(q.shape[1]) + bias
    allowed = documents[:, None] == documents[None, :]
    np.testing.assert_allclose(
        nn.attn(*inputs, mask=keep, score_mod=partial(add_bias, bias=table)).numpy(),
        _reference(scores, allowed, values),
        atol=1e-5,
    )

    row, key = np.indices(allowed.shape)
    window = np.abs(row - key) < 4
    pattern = krn.la.sparse.csr(device, window)
    with krn.trace() as run:
        out = nn.attn(*inputs, mask=pattern, causal=True, mask_mod=keep, score_mod=partial(soften, bias=table))
    expected = _reference(scores * 0.5 + (row == key), allowed & window & (key <= row), values)
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)
    log.info("[device %s] %s", device.target.arch, run.decision("attention").implementation)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
