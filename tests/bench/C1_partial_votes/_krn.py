"""Correctness folder C1 (partial votes) in krn: ballot, all and any under a partial member mask, on every thread of
65536 warps, against the closed form of common.py.

Lanes 16 to 31 always take part, and lane j below 16 takes part when bit j of its warp's code is set. The member mask
is a full-warp ballot of participation, then each vote names it. apple_m4 refuses a vote under a partial member mask by
name (Metal's simdgroup votes cover all 32 lanes), and the CPU's one-lane warp refuses it too, since a member mask
names lanes that warp does not have. A target whose groups hold 16 lanes has no warp of 32 to vote in. Each such item is
skipped as unsupported with the refusal in its reason, and never passes.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import TargetError


@kernel
def votes(codes: Vector[T.u16], ballots: Vector[T.u64], alls: Vector[T.i32], anys: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    lane = i % 32
    code = codes[i // 32]
    member = lane >= 16 or ((code >> lane) & 1) == 1
    predicate = T.u1(((code >> ((lane + 5) % 16)) & 1) == 1)
    mask = warp.ballot(member)
    ballots[i] = warp.ballot(predicate, mask=mask)
    alls[i] = 1 if warp.all(predicate, mask=mask) else 0
    anys[i] = 1 if warp.any(predicate, mask=mask) else 0


@setup
def check(data, bench, device):
    if 1 < device.target.warp_size < 32:
        raise NamedRefusal(f"unsupported on {device.target.arch}: its groups hold {device.target.warp_size} lanes")
    with device:
        (codes,) = data.inputs
        threads = 32 * codes.size
        ballots, alls, anys = (
            krn.empty(threads, dtype=T.u64, device=device),
            krn.empty(threads, dtype=T.i32, device=device),
            krn.empty(threads, dtype=T.i32, device=device),
        )
        try:
            bench(votes)(
                krn.tensor(codes, device=device), ballots, alls, anys, launch=Blocks(threads // 256, threads=256)
            )
        except TargetError as error:
            if "partial member mask" not in str(error):
                raise
            raise NamedRefusal(
                f"unsupported on {device.target.arch}: krn refuses the vote by name: {error.reason}"
            ) from error
        columns = [ballots.numpy().astype(np.float64), alls.numpy().astype(np.float64), anys.numpy().astype(np.float64)]
        data.check(np.stack(columns, axis=1))
