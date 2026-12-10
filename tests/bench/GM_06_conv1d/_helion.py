"""GPU MODE problem 6 in Helion: the valid 1-D correlation out[i] = sum over k of x[i + k] w[k].

The flat elementwise form of Helion's examples/add.py (revision bfa02d4f): one hl.tile over the outputs in 1024-element
tiles with 4 warps, the taps unrolled with hl.static_range, each an hl.load of the input shifted by the tap and scaled
by its weight; the overlapping taps of a tile hit L1, so its span and halo come from DRAM once. FMA contraction off;
float32 arithmetic for every input type, stored back in the input's type."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def conv1d_kernel(x: torch.Tensor, w: torch.Tensor, taps: hl.constexpr) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    n = x.size(0)
    out = torch.empty([n - taps + 1], dtype=x.dtype, device=x.device)
    for tile in hl.tile(out.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for k in hl.static_range(taps):
            acc = acc + hl.load(x, [tile.index + k], extra_mask=tile.index + k < n).to(torch.float32) * w[k]
        out[tile] = acc
    return out


def conv1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.shape[0] < w.shape[0]:
        return x[:0]
    return conv1d_kernel(x, w, w.numel())


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    x, w = data.inputs
    data.check(to_numpy(bench(conv1d)(hold(x, "cuda"), hold(w, "cuda"))))
