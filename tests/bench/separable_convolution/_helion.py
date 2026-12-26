"""KernelBench level 1, problem 87 in Helion: a pointwise 2-D convolution, a 1 by 1 kernel, no bias.

A plain GEMM over channels at every pixel, Helion's examples/matmul.py (revision bfa02d4f) with the sample as a third
tile axis: an hl.tile over samples, output channels and pixels, K in input-channel tiles, each step
torch.addmm(acc, w tile, x[sample] tile), the weights shared by every sample; fixed 128 by 128 by 32 tiles, the ragged
edges masked by the compiler; int64 indices, since the output holds more than 2^31 elements at kb. The dots are IEEE
float32 (dot_precision "ieee"), FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    index_dtype=torch.int64,
    config=helion.Config(
        block_sizes=[1, 128, 128, 32], num_warps=8, num_stages=2, _triton_config_enable_fp_fusion=False
    ),
)
def pointwise_kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    batch, in_c, pixels = x.size()
    out_c = w.size(0)
    out = torch.empty([batch, out_c, pixels], dtype=torch.float32, device=x.device)
    for tile_n, tile_o, tile_p in hl.tile([batch, out_c, pixels]):
        acc = hl.zeros([tile_o, tile_p], dtype=torch.float32)
        for tile_c in hl.tile(in_c):
            acc = torch.addmm(acc, w[tile_o, tile_c], x[tile_n.begin, tile_c, tile_p])
        out[tile_n.begin, tile_o, tile_p] = acc
    return out


def pointwise_conv2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, in_c, height, width = x.shape
    out = pointwise_kernel(x.view(batch, in_c, height * width), w.view(w.shape[0], in_c))
    return out.view(batch, -1, height, width)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(pointwise_conv2d)(hold(x, "cuda"), hold(w, "cuda"))))
