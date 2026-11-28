"""KernelBench level 1, problem 97 in Helion: softmax(Q K^T / sqrt(E)) V, the attention kernel of upstream
examples/attention.py (revision v1.6.0), its online softmax in exp2 with the running maximum m_i and sum l_i, the
score matrix never stored. Products are float32 at IEEE precision (dot_precision "ieee", the default is TF32),
fast_math is left off (upstream sets it) and FMA contraction is off. The head width E = 1024 does not fit upstream's
whole-row Q and K tiles in shared memory, so Q K^T sums tiles of the head; the accumulator takes its shape from a slice
of Q, since `hl.zeros` of the head width fails to trace against the `:` slice of V at the small size's E = 7. The
blocks are the fastest of a sweep on the RTX 4090 at mid, ties within 1% going to the smaller tile."""

import math

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(
        block_sizes=[1, 32, 16, 128], num_warps=8, num_stages=1, _triton_config_enable_fp_fusion=False
    ),
)
def attention(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = 1.44269504 / math.sqrt(head_dim)  # 1/log(2), so exp2 gives the softmax's exp
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = torch.zeros_like(q_view[tile_b, tile_m, :])
        for tile_n in hl.tile(n_dim):
            qk = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
            for tile_e in hl.tile(head_dim):
                qk = torch.baddbmm(qk, q_view[tile_b, tile_m, tile_e], k_view[tile_b, tile_n, tile_e].transpose(1, 2))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1) * qk_scale)
            p = torch.exp2(qk * qk_scale - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = torch.baddbmm(acc * alpha[:, :, None], p, v_view[tile_b, tile_n, :])
            m_i = m_ij
        out[tile_b, tile_m, :] = acc / l_i[:, :, None]
    return out.view(q_in.size())


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    q, k, v = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(attention)(q, k, v)))
