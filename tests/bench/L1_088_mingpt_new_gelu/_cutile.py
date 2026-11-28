"""KernelBench level 1, problem 88 in cuTile: MinGPT's tanh GELU on the flat float32 tensor, one tile of
TILE elements per block, in the one-dimensional tile form of the cuTile vector addition sample. The tanh GELU
body; ct.tanh rounds in full precision by default."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

TILE = 1024


@ct.kernel
def gelu_kernel(x, y, tile: ct.Constant[int]):
    bid = ct.bid(0)
    v = ct.load(x, index=(bid,), shape=(tile,), padding_mode=ct.PaddingMode.ZERO)
    ct.store(y, index=(bid,), tile=0.5 * v * (1.0 + ct.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))))


def tanh_gelu(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1)
    y = torch.empty_like(flat)
    ct.launch(torch.cuda.current_stream(), ((flat.shape[0] + TILE - 1) // TILE,), gelu_kernel, (flat, y, TILE))
    torch.cuda.synchronize()
    return y.view(x.shape)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(tanh_gelu)(torch.as_tensor(x, device="cuda")).cpu().numpy())
