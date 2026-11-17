"""KernelBench level 1, problem 23 in cuTile: the softmax of each row of 393216 columns. A block owns ROWS rows
and streams their columns through COLS-wide tiles, carrying the running maximum and scaled sum as the online
softmax of the cuTile attention sample. A second pass writes the normalized tiles. Padding is -inf: neutral in
the maximum, zero in the sum."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

ROWS = 1
COLS = 1024


@ct.kernel
def softmax_kernel(x, y, rows: ct.Constant[int], cols: ct.Constant[int]):
    bid = ct.bid(0)
    chunks = ct.num_tiles(x, axis=1, shape=(rows, cols))
    peak = ct.full((rows, 1), -3.0e38, dtype=ct.float32)
    total = ct.zeros((rows, 1), dtype=ct.float32)
    for c in range(chunks):
        v = ct.load(x, index=(bid, c), shape=(rows, cols), padding_mode=ct.PaddingMode.NEG_INF)
        new_peak = ct.maximum(peak, ct.max(v, axis=1, keepdims=True))
        total = total * ct.exp(peak - new_peak) + ct.sum(ct.exp(v - new_peak), axis=1, keepdims=True)
        peak = new_peak
    for c in range(chunks):
        v = ct.load(x, index=(bid, c), shape=(rows, cols), padding_mode=ct.PaddingMode.NEG_INF)
        ct.store(y, index=(bid, c), tile=ct.exp(v - peak) / total)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    ct.launch(torch.cuda.current_stream(), ((x.shape[0] + ROWS - 1) // ROWS,), softmax_kernel, (x, y, ROWS, COLS))
    torch.cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
