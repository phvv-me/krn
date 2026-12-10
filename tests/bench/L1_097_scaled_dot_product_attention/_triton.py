"""KernelBench level 1, problem 97 in Triton: softmax(Q K^T / sqrt(E)) V, the fused forward of the Triton tutorial
python/tutorials/06-fused-attention.py (revision v3.9.0, FlashAttention 2), non-causal stage only. One program per
block of BLOCK_M queries and per (batch, head) walks the keys in blocks of BLOCK_N, carrying the running maximum m_i,
the running sum l_i and the unnormalized output, so the score matrix is never stored; the exponent is the tutorial's
exp2 of scores prescaled by log2(e) / sqrt(E), in float32. Both products are float32 at IEEE precision (no TF32). The
head width E = 1024 is too wide for the tutorial's whole-row Q in shared memory, so Q K^T sums BLOCK_E-wide slices of
Q and K. Tiles: the fastest of a sweep on the RTX 4090 at mid, ties within 1% going to the smaller tile."""

import math

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.triton_grid import grids, tile_id

BLOCK_M, BLOCK_N, BLOCK_E, WARPS, STAGES = 16, 16, 128, 4, 2


@triton.jit
def attention_kernel(
    o_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    seq,
    qk_scale,
    EMB: tl.constexpr,
    HEAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
    ROW_TILES: tl.constexpr,
    FIRST: tl.constexpr,
):
    tile = tile_id(FIRST)
    base = (tile // ROW_TILES) * seq * EMB
    queries = (tile % ROW_TILES) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    offs_e = tl.arange(0, BLOCK_E)
    dims = tl.arange(0, HEAD)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD], dtype=tl.float32)
    for start_n in range(0, seq, BLOCK_N):
        keys = start_n + offs_n
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for start_e in range(0, HEAD, BLOCK_E):
            cols = start_e + offs_e
            q_mask = (queries[:, None] < seq) & (cols[None, :] < EMB)
            q = tl.load(q_ptr + base + queries[:, None] * EMB + cols[None, :], mask=q_mask, other=0.0)
            k_mask = (keys[None, :] < seq) & (cols[:, None] < EMB)
            k = tl.load(k_ptr + base + keys[None, :] * EMB + cols[:, None], mask=k_mask, other=0.0)
            qk = tl.dot(q, k, qk, input_precision="ieee")
        qk = tl.where(keys[None, :] < seq, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        v_mask = (keys[:, None] < seq) & (dims[None, :] < EMB)
        v = tl.load(v_ptr + base + keys[:, None] * EMB + dims[None, :], mask=v_mask, other=0.0)
        acc = tl.dot(p, v, acc * alpha[:, None], input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_ij
    o_mask = (queries[:, None] < seq) & (dims[None, :] < EMB)
    tl.store(o_ptr + base + queries[:, None] * EMB + dims[None, :], acc / l_i[:, None], mask=o_mask)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    batch, heads, seq, emb = q.shape
    head = max(16, triton.next_power_of_2(emb))  # a dot takes no side below 16
    o = torch.empty_like(q)
    row_tiles = triton.cdiv(seq, BLOCK_M)
    for grid, first in grids(row_tiles * batch * heads):
        attention_kernel[grid](
            o,
            q,
            k,
            v,
            seq,
            math.log2(math.e) / math.sqrt(emb),
            EMB=emb,
            HEAD=head,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_E=min(BLOCK_E, head),
            ROW_TILES=row_tiles,
            FIRST=first,
            num_warps=WARPS,
            num_stages=STAGES,
        )
    return o


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    q, k, v = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(attention)(q, k, v)))
