"""Correctness folder A1 in Helion: one item per pattern adds one to the bin of its low byte with hl.atomic_add
(helion/language/atomic_ops.py, revision v1.6.0), into u32, float16 and bfloat16 bins, the index a tensor of bins as
the gather of examples/embedding.py; the 1-D tile loop of examples/add.py over the patterns, so every tile's adds
collide on the bins. A fixed Config of 1024-pattern tiles, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4))
def histogram(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    counts = torch.zeros([256], dtype=torch.uint32, device=codes.device)
    halves = torch.zeros([256], dtype=torch.float16, device=codes.device)
    brains = torch.zeros([256], dtype=torch.bfloat16, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        low = codes[tile].to(torch.int32) & 0xFF
        hl.atomic_add(counts, [low], 1)
        hl.atomic_add(halves, [low], 1.0)
        hl.atomic_add(brains, [low], 1.0)
    return counts, halves, brains


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    bins = bench(histogram)(hold(codes, "cuda"))
    data.check(np.stack([to_numpy(column).astype(np.float64) for column in bins], axis=1))
