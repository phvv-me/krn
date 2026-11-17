"""Flash attention 1, forward: softmax(Q K^T / sqrt(d)) V in one pass over the keys and values

Each block owns one query tile of one head and walks the key and value tiles once, keeping the running row maximum
`m`, the running row sum `total` and the output `acc`. When a new key tile raises the maximum, the old sums are
rescaled by `exp2(m - m_new)`, so the final `acc / total` is the exact softmax and the score matrix never leaves the
block. The scores carry `log2(e) / sqrt(d)`, which lets every exponential be `exp2`. A key tile that runs past the
sequence is invalid lanes, so it takes no part in the maximum, the sum or the product with V, and a causal mask is one
`where` on the positions of the two tiles. The device output is checked against a float64 NumPy attention. Its
tolerance of 2e-3 covers the float16 rounding of the output and of the weights before the product with V, for values
of magnitude about one.

Milestone: 13
Topics: attention, online softmax, batched heads, causal masks, ragged tiles
Needs: 520_tiles_softmax_rows_longer_than_a_tile, 600_dense_write_a_tiled_gemm
"""

import logging
import math

import numpy as np

import krn
from krn import Const, Tensor, Tiles, arange, block, kernel, struct, zeros
from krn import math as kmath
from krn import types as T
from krn.math import where

log = logging.getLogger("650_dense_compute_flash_attention")


@struct
class Tiling:
    bq: Const[int] = 16
    bk: Const[int] = 16
    d: Const[int] = 64
    causal: Const[bool] = False


@kernel
def flash_attention(
    t: Tiling,
    q: Tensor[T.f16, T.L[3]],
    k: Tensor[T.f16, T.L[3]],
    v: Tensor[T.f16, T.L[3]],
    o: Tensor[T.f16, T.L[3]],
    scale: T.f32,
) -> None:
    rows, head = block.tile(t.bq), block.index().y
    q_pos = arange(t.bq, 0, rank=2, start=block.index().x * t.bq)
    m, total, acc = zeros(T.f32, t.bq, 1).sub(1.0e30), zeros(T.f32, t.bq, 1), zeros(T.f32, t.bq, t.d)
    qt = q[head, rows, 0 : t.d]
    for c in range(0, k.shape[1], t.bk):
        s = (qt @ k[head, c : c + t.bk, 0 : t.d].transpose()).mul(scale)
        if t.causal:
            s = where(arange(t.bk, 1, rank=2, start=c) <= q_pos, s, -1.0e30)
        m_new = kmath.max(m, s.max(keepdims=True))
        p, corr = (s - m_new).exp2(), (m - m_new).exp2()
        total *= corr
        total += p.sum(keepdims=True)
        acc *= corr
        acc += p.to(T.f16) @ v[head, c : c + t.bk, 0 : t.d]
        m = m_new
    o[head, rows, 0 : t.d] = (acc / total).to(T.f16)


def reference(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool) -> np.ndarray:
    """softmax(Q K^T / sqrt(d)) V the plain way, in float64: the scores, the softmax, then the product."""
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    s = q @ k.transpose(0, 2, 1) / math.sqrt(q.shape[-1])
    if causal:
        s = np.where(np.tril(np.ones(s.shape[-2:], bool)), s, -np.inf)
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    return (p / p.sum(axis=-1, keepdims=True)) @ v


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    heads, seq = 2, 200  # 200 is not a multiple of the 16-row tile: the last key and query tiles are ragged
    for d, causal in ((64, False), (128, True)):
        q_host, k_host, v_host = (rng.standard_normal((heads, seq, d)).astype(np.float16) for _ in range(3))
        o = np.zeros((heads, seq, d), np.float16)
        scale = math.log2(math.e) / math.sqrt(d)
        t = Tiling(d=d, causal=causal)
        flash_attention[device](t, q_host, k_host, v_host, o, scale, launch=Tiles((heads, seq), (1, t.bq)))
        want = reference(q_host, k_host, v_host, causal)
        np.testing.assert_allclose(o.astype(np.float64), want, atol=2e-3)
        log.info(
            "%s attention of %d heads over %d tokens, d=%d, causal=%s, agrees with numpy",
            level,
            heads,
            seq,
            d,
            causal,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
