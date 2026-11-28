"""KernelBench level 1, problem 76 in Helion: a dense 1-D convolution, stride 3, padding 0, dilation 4, one group, no
bias.

Implicit GEMM after Helion's examples/matmul.py (revision bfa02d4f): an hl.tile over samples, output channels and
output positions, and for each kernel tap a loop over input-channel tiles that gathers the input at position * stride
- padding + tap * dilation (taps outside the input load as zero) and adds the tap's weight tile times it with
torch.addmm, so no im2col buffer is written. Fixed 128 by 128 by 16 tiles, the fastest of 6 configs and 2 loop orders
tried on the RTX 5080; int64 indices, since the input holds more than 2^31 elements at kb. The dots are IEEE float32
(dot_precision "ieee"), FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

STRIDE, PADDING, DILATION = 3, 0, 4


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    index_dtype=torch.int64,
    config=helion.Config(
        block_sizes=[1, 128, 128, 16], num_warps=8, num_stages=3, _triton_config_enable_fp_fusion=False
    ),
)
def conv1d_kernel(
    x: torch.Tensor,
    w: torch.Tensor,
    out_len: int,
    kernel: hl.constexpr,
    stride: hl.constexpr,
    padding: hl.constexpr,
    dilation: hl.constexpr,
) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, in_c, length = x.size()
    out_c = w.size(0)
    out = torch.empty([batch, out_c, out_len], dtype=torch.float32, device=x.device)
    for tile_n, tile_o, tile_l in hl.tile([batch, out_c, out_len]):
        acc = hl.zeros([tile_o, tile_l], dtype=torch.float32)
        for tap in hl.static_range(kernel):
            i = tile_l.index * stride - padding + tap * dilation
            valid = ((i >= 0) & (i < length))[None, :]
            for tile_c in hl.tile(in_c):
                acc = torch.addmm(acc, w[tile_o, tile_c, tap], hl.load(x, [tile_n.begin, tile_c, i], extra_mask=valid))
        out[tile_n.begin, tile_o, tile_l] = acc
    return out


def conv1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    kernel = w.shape[2]
    out_len = (x.shape[2] + 2 * PADDING - DILATION * (kernel - 1) - 1) // STRIDE + 1
    return conv1d_kernel(x, w, out_len, kernel, STRIDE, PADDING, DILATION)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(conv1d)(hold(x, "cuda"), hold(w, "cuda"))))
