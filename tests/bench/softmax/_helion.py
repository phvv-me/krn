"""The softmax and the log softmax of each row in Helion, after examples/softmax.py (revision v1.6.0). A row of at most
ROW_MAX columns is loaded whole and held in registers (upstream softmax); a longer row, such as the 393216 columns of
mid and kb, streams through 4096-column tiles, carrying its running maximum and scaled sum, then a second pass writes
the normalized values (upstream softmax_two_pass). fast_math is left off, so exp, log and division are exact; FMA
contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

ROW_MAX = 4096


@helion.kernel(config=helion.Config(block_sizes=[1], num_warps=8, _triton_config_enable_fp_fusion=False))
def softmax_row_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        values = x[tile_m, :]
        e = torch.exp(values - torch.amax(values, dim=1)[:, None])
        out[tile_m, :] = e / e.sum(dim=1)[:, None]
    return out


@helion.kernel(config=helion.Config(block_sizes=[4, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def softmax_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            mi_next = torch.maximum(mi, torch.amax(values, dim=1))
            di = di * torch.exp(mi - mi_next) + torch.exp(values - mi_next[:, None]).sum(dim=1)
            mi = mi_next
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = torch.exp(x[tile_m, tile_n] - mi[:, None]) / di[:, None]
    return out


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    return softmax_row_kernel(x) if x.shape[1] <= ROW_MAX else softmax_kernel(x)


@helion.kernel(config=helion.Config(block_sizes=[1], num_warps=8, _triton_config_enable_fp_fusion=False))
def log_softmax_row_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        values = x[tile_m, :]
        peak = torch.amax(values, dim=1)
        shift = peak + torch.log(torch.exp(values - peak[:, None]).sum(dim=1))
        out[tile_m, :] = values - shift[:, None]
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=32, _triton_config_enable_fp_fusion=False))
def log_softmax_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            mi_next = torch.maximum(mi, torch.amax(values, dim=1))
            di = di * torch.exp(mi - mi_next) + torch.exp(values - mi_next[:, None]).sum(dim=1)
            mi = mi_next
        shift = mi + torch.log(di)
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = x[tile_m, tile_n] - shift[:, None]
    return out


def log_softmax_rows(x: torch.Tensor) -> torch.Tensor:
    return log_softmax_row_kernel(x) if x.shape[1] <= ROW_MAX else log_softmax_kernel(x)


FUNCTIONS = {"softmax": softmax_rows, "log_softmax": log_softmax_rows}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(FUNCTIONS[data.params["function"]])(hold(x, "cuda"))))
