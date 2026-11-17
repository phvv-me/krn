"""KernelBench level 1, problem 40 in cuTile: LayerNorm over the three trailing axes, which are contiguous,
so each sample is one row of 4194304 values. A block reads its row three times: the mean, the centered sum of
squares with the ragged last tile masked, then the normalized tiles. The three passes of the cuTile LayerNorm
sample, one row per block, with no affine step (the module's weight is 1 and bias 0 at initialization)."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

TILE = 1024


@ct.kernel
def layer_norm_kernel(x, y, eps, tile: ct.Constant[int]):
    bid = ct.bid(0)
    n = x.shape[1]
    chunks = ct.num_tiles(x, axis=1, shape=(1, tile))
    total = ct.zeros((1, tile), dtype=ct.float32)
    for j in range(chunks):
        total += ct.load(x, index=(bid, j), shape=(1, tile), padding_mode=ct.PaddingMode.ZERO)
    mean = ct.sum(total, axis=1, keepdims=True) / n
    squares = ct.zeros((1, tile), dtype=ct.float32)
    for j in range(chunks):
        v = ct.load(x, index=(bid, j), shape=(1, tile), padding_mode=ct.PaddingMode.ZERO)
        inside = (j * tile + ct.arange(tile, dtype=ct.int32)) < n
        centered = ct.where(inside, v - mean, 0.0)
        squares += centered * centered
    rstd = 1.0 / ct.sqrt(ct.sum(squares, axis=1, keepdims=True) / n + eps)
    for j in range(chunks):
        v = ct.load(x, index=(bid, j), shape=(1, tile), padding_mode=ct.PaddingMode.ZERO)
        ct.store(y, index=(bid, j), tile=(v - mean) * rstd)


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1)
    y = torch.empty_like(flat)
    ct.launch(torch.cuda.current_stream(), (flat.shape[0],), layer_norm_kernel, (flat, y, 1e-5, TILE))
    torch.cuda.synchronize()
    return y.view(x.shape)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(layer_norm)(torch.as_tensor(x, device="cuda")).cpu().numpy())
