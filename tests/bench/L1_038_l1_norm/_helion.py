"""KernelBench level 1, problem 38 in Helion: L1 normalization, each row divided by the mean of its absolute values.

The row forms of L1_023's Helion softmax, after Helion's examples/softmax.py (revision v1.6.0). A row of at most
ROW_MAX columns is loaded whole and held in registers (upstream softmax); a longer row, such as the 65535 columns of mid
and kb, is summed through 4096-column tiles into a float32 accumulator, then a second pass divides each value (upstream
softmax_two_pass), 32 warps per row, the fastest fixed config on the RTX 4090. FMA contraction off; float32
throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

ROW_MAX = 4096


@helion.kernel(config=helion.Config(block_sizes=[1], num_warps=8, _triton_config_enable_fp_fusion=False))
def l1_norm_row_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    n = x.size(1)
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        values = x[tile_m, :]
        out[tile_m, :] = values / (values.abs().sum(dim=1) / n)[:, None]
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=32, _triton_config_enable_fp_fusion=False))
def l1_norm_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + x[tile_m, tile_n].abs().sum(dim=1)
        mean = total / n
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = x[tile_m, tile_n] / mean[:, None]
    return out


def l1_norm(x: torch.Tensor) -> torch.Tensor:
    return l1_norm_row_kernel(x) if x.shape[1] <= ROW_MAX else l1_norm_kernel(x)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(l1_norm)(hold(x, "cuda"))))
