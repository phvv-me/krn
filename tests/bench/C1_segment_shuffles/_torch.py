"""Correctness folder C1 (segments) in eager PyTorch: every thread's 485 shuffle results as one gather, on CUDA or MPS.
For each segment width, the lane each column reads is worked out as common.py states it (the source read from the
thread's own value, then the xor masks, up deltas and down deltas, a source outside the segment giving the thread's own
lane), and the values are gathered at those lanes of the thread's warp. torch has no warp shuffle: the gather stands in
for shfl, shfl_xor, shfl_up and shfl_down."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

LANES = 32
WIDTHS = (2, 4, 8, 16, 32)


def shuffles(values: torch.Tensor) -> torch.Tensor:
    v = values.view(-1, LANES)
    warps = v.shape[0]
    lane = torch.arange(LANES, device=values.device)
    steps = torch.arange(LANES, device=values.device)[None, :]
    blocks = []
    for width in WIDTHS:
        base = (lane // width * width)[:, None]
        moved = torch.cat([lane[:, None] ^ steps, lane[:, None] - steps, lane[:, None] + steps], dim=1)
        fixed = torch.where((moved >= base) & (moved < base + width), moved, lane[:, None])
        source = base[None] + (v[:, :, None] & (LANES - 1)) % width
        blocks += [source, fixed.expand(warps, -1, -1)]
    warp_base = torch.arange(warps, device=values.device)[:, None, None] * LANES
    return values[torch.cat(blocks, dim=2) + warp_base].view(values.numel(), -1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    out = bench(shuffles)(torch.as_tensor(codes.astype(np.int32), device=name))
    data.check(out.cpu().numpy().astype(np.float64))
