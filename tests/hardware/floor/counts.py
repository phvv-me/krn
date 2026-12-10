"""How many times each function runs in one warm call of the floor-bound library calls, on one device kind: the calls
cProfile counts over 500 calls, over 500, for the functions whose name holds one of the patterns. argv: the device kind,
then the patterns."""

import cProfile
import logging
import pstats
import sys
from functools import partial

import numpy as np

import krn
from krn import T, la, lib, math
from krn.lib import maps

logging.basicConfig(level=logging.INFO, format="%(message)s")
CALLS = 500
rng = np.random.default_rng(0)
kind, patterns = sys.argv[1], sys.argv[2:]
device = next(each for each in krn.devices() if each.kind == kind)


def tensor(*shape: int) -> krn.Tensor:
    return krn.tensor(rng.uniform(-1, 1, shape).astype(np.float32), device=device)


one, out, rows, cube = tensor(1), krn.empty(1, dtype=T.f32, device=device), tensor(4, 8), tensor(1, 4, 4, 4)
left, column = tensor(4, 4), tensor(4, 1)
for label, call in (
    ("each cos 1", partial(maps.each, one, out, fn=math.cos, acc=T.f32)),
    ("softmax 4x8", partial(la.softmax, rows)),
    ("layer norm 1x4x4x4", partial(la.normalize, cube, 3, center=math.mean, scale=partial(math.rms, eps=1e-5))),
    ("matvec 4x4 @ 4x1", partial(lib.matmul, left, column)),
    ("sum 4x8", partial(rows.sum, axis=1)),
    ("cumsum 1", partial(one.cumsum, axis=0)),
):
    for _ in range(100):
        call()
    device.sync()
    profile = cProfile.Profile()
    profile.enable()
    for _ in range(CALLS):
        call()
    device.sync()
    profile.disable()
    stats = pstats.Stats(profile).stats  # pyrefly: ignore  # pstats keeps its table untyped
    found = sorted(
        (f"{name} ({file.rsplit('/krn/', 1)[-1]}:{line})", calls / CALLS)
        for (file, line, name), (_, calls, *_) in stats.items()
        if any(pattern in name for pattern in patterns)
    )
    logging.info("%s: %s", label, ", ".join(f"{name} {count:g}" for name, count in found))
