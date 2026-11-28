"""Correctness folder C1 (partial votes) in Helion: ballot, all and any under each warp's member mask, a tile of warps
by their 32 lanes, the ballot a sum of bit weights over the members whose predicate holds and all and any reductions
over the members, written to each of the warp's 32 threads, in the 2-D tile loop of examples/add.py (revision v1.6.0).
Helion has no warp vote; its hl.inline_asm_elementwise leaves which lane holds which element to the compiler, so the
reduction over a row of lanes stands in for the vote, as in the torch version. A fixed Config, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[32], num_warps=4))
def votes(codes: torch.Tensor) -> torch.Tensor:
    out = torch.empty([codes.size(0), 32, 3], dtype=torch.int64, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        code = codes[tile][:, None]
        lane = hl.arange(32).to(torch.int64)[None, :]
        member = (lane >= 16) | (((code >> lane) & 1) == 1)
        predicate = ((code >> ((lane + 5) % 16)) & 1) == 1
        ballot = torch.where(member & predicate, 1 << lane, 0).sum(dim=1)
        everyone = ((member & ~predicate).to(torch.int64).sum(dim=1) == 0).to(torch.int64)
        someone = ((member & predicate).to(torch.int64).sum(dim=1) > 0).to(torch.int64)
        spread = lane * 0
        out[tile, :, 0] = ballot[:, None] + spread
        out[tile, :, 1] = everyone[:, None] + spread
        out[tile, :, 2] = someone[:, None] + spread
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    out = bench(votes)(hold(codes.astype(np.int64), "cuda"))
    data.check(to_numpy(out).reshape(-1, 3).astype(np.float64))
