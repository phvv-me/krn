"""Online attention: the softmax of Q K^T over streamed key tiles, one running maximum, sum and product per query row

Each block owns one tile of query rows and streams the key and value tiles once. The running maximum `high`, the
running weight sum `total` and the running product `acc` are rescaled by `exp(high - next_high)` whenever a key tile
raises the maximum, so after the last tile `acc / total` is the exact softmax-weighted mean of the values, and the
score matrix never exists in full. Natural exponentials are used here, so the scale carries no base-2 conversion. The
output is float32 throughout: the probabilities are not cast to float16 before the product with V. A key tile that runs
past the sequence is a ragged tail, handled by the `pipelined` slice, which contributes neither maxima, weights nor
values. The first case, one query and three keys of zeros, has equal weights, so its output is the mean of V, 14/3. The
second case is ragged in both query and key tiles and is checked against a float64 NumPy attention.

Milestone: 13
Topics: attention, online softmax, streamed key tiles, ragged tails
Needs: 520_tiles_softmax_rows_longer_than_a_tile, 600_dense_write_a_tiled_gemm
"""

import logging
import math

import numpy as np

import krn
from krn import Const, Matrix, block, full, kernel, pipelined, struct, zeros
from krn import math as kmath
from krn import types as T

log = logging.getLogger("655_dense_stream_attention_online")


@struct
class Attention:
    queries: Const[int] = 16
    keys: Const[int] = 32
    dims: Const[int] = 8
    values: Const[int] = 5


@kernel
def attention(
    s: Attention, q: Matrix[T.f32], k: Matrix[T.f32], v: Matrix[T.f32], scale: T.f32, out: Matrix[T.f32]
) -> None:
    rows = block.tile(s.queries)
    high = full(T.f32, -1.0e30, s.queries, 1)
    total = zeros(T.f32, s.queries, 1)
    acc = zeros(T.f32, s.queries, s.values)
    for keys in pipelined(k.shape[0], s.keys):
        scores = (q[rows, 0 : s.dims] @ k[keys, 0 : s.dims].transpose()) * scale
        next_high = kmath.max(high, scores.max(keepdims=True))
        correction = (high - next_high).exp()
        weights = (scores - next_high).exp()
        total = total * correction + weights.sum(keepdims=True)
        acc = acc * correction + weights @ v[keys, 0 : s.values]
        high = next_high
    out[rows, 0 : s.values] = acc / total


def reference(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """softmax(scale * Q K^T) V the plain way, in float64: the scores, the softmax, then the product."""
    s = (q.astype(np.float64) @ k.astype(np.float64).T) * scale
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v.astype(np.float64)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    tiny_q = np.zeros((1, 2), np.float32)
    tiny_k = np.zeros((3, 2), np.float32)
    tiny_v = np.array([[2], [4], [8]], np.float32)
    tiny = np.zeros((1, 1), np.float32)
    attention(Attention(queries=1, keys=2, dims=2, values=1), tiny_q, tiny_k, tiny_v, 1.0, tiny)
    np.testing.assert_allclose(tiny, [[14 / 3]], rtol=1e-6)
    log.info("%s three equal keys give the mean of V, %.6f, as 14/3", level, float(tiny[0, 0]))

    rng = np.random.default_rng(0)
    rows, keys, d, dv = 37, 70, 8, 5  # 37 is not a multiple of the 16-row tile, 70 not of the 32-key tile
    q = rng.standard_normal((rows, d)).astype(np.float32)
    k = rng.standard_normal((keys, d)).astype(np.float32)
    v = rng.standard_normal((keys, dv)).astype(np.float32)
    scale = 1 / math.sqrt(d)
    got = np.zeros((rows, dv), np.float32)
    attention(Attention(), q, k, v, scale, got)
    want = reference(q, k, v, scale)
    error = float(np.abs(got - want).max())
    assert error <= 1e-5, error
    log.info("%s online attention of %d queries over %d keys: max abs error %.2e <= 1.00e-05", level, rows, keys, error)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
