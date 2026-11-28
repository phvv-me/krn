"""Correctness folder C1 (partial votes) in NumPy: each warp's member mask as a boolean row, the ballot as a sum of
bit weights, and all and any as reductions over the members, checked against the closed form of common.py on every
thread."""

import numpy as np
from kbench import setup

LANES = 32


@setup
def check(data):
    (codes,) = data.inputs
    code = codes.astype(np.uint64)[:, None]
    lane = np.arange(LANES, dtype=np.uint64)[None, :]
    member = (lane >= 16) | (((code >> lane) & 1) == 1)
    predicate = ((code >> ((lane + 5) % 16)) & 1) == 1
    ballot = (np.where(member & predicate, np.uint64(1) << lane, np.uint64(0))).sum(axis=1, dtype=np.uint64)
    everyone = np.all(~member | predicate, axis=1)
    someone = np.any(member & predicate, axis=1)
    per_warp = np.stack([ballot, everyone.astype(np.uint64), someone.astype(np.uint64)], axis=1)
    data.check(np.repeat(per_warp, LANES, axis=0).astype(np.float64))
