"""Correctness folder C1 (partial votes) in eager PyTorch: each warp's member lanes and predicates as boolean rows of
32 lanes, the ballot as a sum of bit weights over the members whose predicate holds, and all and any as reductions over
the members, repeated for each of the warp's 32 threads, on CUDA or MPS. torch has no warp vote: the reductions over a
row of lanes stand in for ballot, all and any under the member mask."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

LANES = 32


def votes(codes: torch.Tensor) -> torch.Tensor:
    code = codes[:, None]
    lane = torch.arange(LANES, device=codes.device)
    member = (lane >= 16) | (((code >> lane) & 1) == 1)
    predicate = ((code >> ((lane + 5) % 16)) & 1) == 1
    ballot = torch.where(member & predicate, 1 << lane, 0).sum(dim=1)
    everyone = (~member | predicate).all(dim=1)
    someone = (member & predicate).any(dim=1)
    return torch.stack([ballot, everyone.long(), someone.long()], dim=1).repeat_interleave(LANES, dim=0)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(bench(votes)(torch.as_tensor(codes.astype(np.int64), device=name)).cpu().numpy().astype(np.float64))
