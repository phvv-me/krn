"""KernelBench level 1, the scans along rows in Helion, one kernel a scan.

Helion's own scans (helion/language/scan_ops.py, revision v1.6.0): `torch.cumsum` and `torch.cumprod` inside the
tile loop over rows. The int32 vector is one row of 4096-column tiles with eight warps, whose adds wrap as two's
complement, the inclusive sum and the exclusive one (the inclusive less the element) written side by side."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

from tests.bench.L1_scan.common import mixed


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def cumprod_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.full([tile_m], 1.0, dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            out[tile_m, tile_n] = torch.cumprod(values, dim=1) * carry[:, None]
            carry = carry * torch.prod(values, dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def cumsum_reverse_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            cols = n - 1 - tile_n.index
            inside = (cols >= 0)[None, :]
            values = hl.load(x, [tile_m, cols], extra_mask=inside)
            hl.store(out, [tile_m, cols], torch.cumsum(values, dim=1) + carry[:, None], extra_mask=inside)
            carry = carry + values.sum(dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def cumsum_exclusive_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            out[tile_m, tile_n] = carry[:, None] + (torch.cumsum(values, dim=1) - values)
            carry = carry + values.sum(dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[4, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def masked_cumsum_kernel(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = torch.where(mask[tile_m, tile_n] >= 0.5, x[tile_m, tile_n], 0.0)
            out[tile_m, tile_n] = torch.cumsum(values, dim=1) + carry[:, None]
            carry = carry + values.sum(dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=8))
def wrapped_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, n, 2], dtype=torch.int32, device=x.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.int32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            inclusive = (torch.cumsum(values, dim=1) + carry[:, None]).to(torch.int32)
            out[tile_m, tile_n, 0] = inclusive
            out[tile_m, tile_n, 1] = inclusive - values
            carry = (carry + values.sum(dim=1)).to(torch.int32)
    return out


def wrapped_cumsums(x: torch.Tensor) -> torch.Tensor:
    return wrapped_kernel(x.view(1, -1)).view(-1, 2)


SCANS = {
    "cumprod": cumprod_kernel,
    "reverse": cumsum_reverse_kernel,
    "exclusive": cumsum_exclusive_kernel,
    "masked": masked_cumsum_kernel,
    "wrapped": wrapped_cumsums,
}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    scan = data.params["scan"]
    inputs = [mixed(*data.inputs)] if scan == "wrapped" else data.inputs
    data.check(to_numpy(bench(SCANS[scan])(*(hold(v, "cuda") for v in inputs))).astype(np.float64))
