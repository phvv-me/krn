"""Correctness folder C1 (partial votes) in Triton: ballot, all and any under each warp's member mask, from the PTX vote
instruction through tl.inline_asm_elementwise (python/triton/language/core.py, revision v3.9.0), since Triton has no
warp vote of its own. A program is 128 lanes in 4 warps, one thread a lane (the 1-D blocked layout of 32 * num_warps
elements puts element i on thread i), on the flat grid of the vector-add tutorial (python/tutorials/01-vector-add.py).
As in the krn version, the member mask is the full-warp vote.sync.ballot of participation; the ballot under it is the
full-warp ballot of the predicate and-ed with the mask, which is what vote.sync under that mask returns to each member,
and every lane, member or not, receives it, as the folder's reference has; all is the ballot equal to the mask and any
the ballot nonzero."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

LANES = 128


@triton.jit
def ballot(predicate):
    return tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
        "=r,r",
        [predicate.to(tl.int32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def votes_kernel(out_ptr, codes_ptr, LANES: tl.constexpr):
    i = tl.program_id(0) * LANES + tl.arange(0, LANES)
    lane = (i % 32).to(tl.uint32)
    code = tl.load(codes_ptr + i // 32).to(tl.uint32)
    members = ballot((lane >= 16) | (((code >> lane) & 1) == 1))
    votes = ballot(((code >> ((lane + 5) % 16)) & 1) == 1) & members
    row = out_ptr + i * 3
    tl.store(row, votes)
    tl.store(row + 1, (votes == members).to(tl.uint32))
    tl.store(row + 2, (votes != 0).to(tl.uint32))


def votes(codes: torch.Tensor) -> torch.Tensor:
    threads = 32 * codes.numel()
    out = torch.empty((threads, 3), dtype=torch.uint32, device=codes.device)
    votes_kernel[(threads // LANES,)](out, codes, LANES=LANES, num_warps=LANES // 32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(votes)(hold(codes, "cuda"))).astype(np.float64))
