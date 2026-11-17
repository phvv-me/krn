"""Correctness folder C1 (partial votes): ballot, all and any under a partial member mask, in Python integers.

Each code is one warp of 32 lanes. Lanes 16 to 31 always take part; lane j below 16 takes part when bit j of the code is
set, so the code is every partial member mask of the lower half. The predicate of lane j is bit (j + 5) mod 16 of the
code. The member mask is the warp ballot of participation, and each lane then votes over the members: ballot returns
the bit of every member whose predicate holds, all and any answer over the members. Every lane of a warp receives the
same three values, so the reference has one row per thread: (ballot, all, any), in the order of the threads.
"""

import numpy as np

LANES = 32


def warp_votes(code: int) -> tuple[int, int, int]:
    """The ballot, the all and the any over the members of the warp of `code`."""
    members = [lane for lane in range(LANES) if lane >= 16 or (code >> lane) & 1]
    predicate = {lane: (code >> ((lane + 5) % 16)) & 1 for lane in range(LANES)}
    ballot = sum(1 << lane for lane in members if predicate[lane])
    everyone = int(all(predicate[lane] for lane in members))
    someone = int(any(predicate[lane] for lane in members))
    return ballot, everyone, someone


def reference(codes: np.ndarray) -> np.ndarray:
    """The three votes of every thread: shape (threads, 3), float64, threads of one warp sharing their values."""
    rows = []
    for code in codes:
        rows.extend([warp_votes(int(code))] * LANES)
    return np.array(rows, np.float64)
