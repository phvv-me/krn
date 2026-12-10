"""Split the device time of small `maps` calls on a device kind: an element a thread against a tile of each run, with
`math.abs` and with `math.cos`, at 1 and 1,000 values, to tell a tile's fixed cost from its function's
(`krn.profile.profile_call`). argv: the device kind, then the runs to try."""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import T, math
from krn.lib.maps import elements, runs
from krn.profile import profile_call

logging.basicConfig(level=logging.INFO, format="%(message)s")
kind, tiles = sys.argv[1], [int(each) for each in sys.argv[2:]]
device = next(each for each in krn.devices() if each.kind == kind)
for length in (1, 1000):
    x = krn.tensor(np.random.default_rng(0).uniform(-1, 1, length).astype(np.float32), device=device)
    y = krn.empty(length, dtype=T.f32, device=device)
    calls = [(f"elements {fn.__name__} {length}", partial(elements, x, y, fn, T.f32)) for fn in (math.abs, math.cos)]
    for run in tiles:
        launch = krn.Tiles((length,), (run,))
        calls.extend(
            (f"runs {run} {fn.__name__} {length}", partial(runs, x, y, fn, T.f32, run, launch=launch))
            for fn in (math.abs, math.cos)
        )
    for label, call in calls:
        logging.info(profile_call(call, device=device, label=f"{kind} {label}").lines(0)[0])
