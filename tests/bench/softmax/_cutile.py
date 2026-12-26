"""KernelBench level 1, problem 23 in cuTile: the softmax of each row, one row per block. The block streams the row
through tiles as wide as the row up to COLS, so a short row is not padded past its next power of two, carrying the
running maximum and scaled sum as the online softmax of the cuTile attention sample (samples/AttentionFMHA.py). A
second pass writes the normalized tiles. Padding is -inf: neutral in the maximum, zero in the sum. COLS is 4096, the
fastest of 1024 to 16384 at mid on the RTX 3090 (3276 to 2935 us)."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

COLS = 4096


@ct.kernel
def softmax_kernel(x, y, cols: ct.Constant[int]):
    bid = ct.bid(0)
    chunks = ct.num_tiles(x, axis=1, shape=(1, cols))
    peak = ct.full((1, 1), -3.0e38, dtype=ct.float32)
    total = ct.zeros((1, 1), dtype=ct.float32)
    for c in range(chunks):
        v = ct.load(x, index=(bid, c), shape=(1, cols), padding_mode=ct.PaddingMode.NEG_INF)
        new_peak = ct.maximum(peak, ct.max(v, axis=1, keepdims=True))
        total = total * ct.exp(peak - new_peak) + ct.sum(ct.exp(v - new_peak), axis=1, keepdims=True)
        peak = new_peak
    for c in range(chunks):
        v = ct.load(x, index=(bid, c), shape=(1, cols), padding_mode=ct.PaddingMode.NEG_INF)
        ct.store(y, index=(bid, c), tile=ct.exp(v - peak) / total)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    cols = min(COLS, 1 << (x.shape[1] - 1).bit_length())
    ct.launch(torch.cuda.current_stream(), (x.shape[0],), softmax_kernel, (x, y, cols))
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
