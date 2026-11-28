"""KernelBench level 1, problem 29 in Helion: Softplus with torch's beta 1 and threshold 20, x above 20 and log(1 + e^x)
elsewhere, as F.softplus(v, beta=1.0, threshold=20.0).

The flat elementwise form of Helion's examples/add.py (revision v1.6.0): one hl.tile over the input viewed flat in
512-element tiles with 8 warps, the ragged last tile masked by the compiler, FMA contraction off; float32 throughout.
The tile, 512 elements with 8 warps, is the fastest at the timed size of a sweep of 512 to 16384 elements and 4 or 8
warps on the RTX 5080 (E1_exp at kb and L1_019 at mid; Helion 1.6.0, 2026-11-24), a tie within 1% going to the smaller
block, which wastes fewer lanes on short inputs."""

import helion
import helion.language as hl
import pytest
import torch
import torch.nn.functional as F
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def softplus_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = F.softplus(v, beta=1.0, threshold=20.0)
    return out


def softplus(x: torch.Tensor) -> torch.Tensor:
    return softplus_kernel(x.view(-1)).view(x.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(softplus)(hold(x, "cuda"))))
