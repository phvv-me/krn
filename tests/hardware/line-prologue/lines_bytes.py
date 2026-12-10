"""Every chunked line form of `normalize`, `softmax` and `log_softmax` on long lines, saved for a byte comparison
between two trees: the test file's centers and scales on lines of 300,000 values in float32 and bfloat16, on lines
across a kept run, and at L1_040's 100 to the fourth.

argv: the folder the outputs are saved in."""

import logging
import math as host_math
import sys
from functools import partial
from pathlib import Path

import ml_dtypes
import numpy as np

import krn
from krn import la, math
from krn.la import log_softmax, normalize, origin, softmax

logging.basicConfig(level=logging.INFO, format="%(message)s")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
EPS = 1e-5
FORMS = {
    "layer": (math.mean, partial(math.rms, eps=EPS)),
    "rms": (origin, partial(math.rms, eps=EPS)),
    "minmax": (math.amin, math.ptp),
    "l1": (origin, partial(la.norm, ord=1)),
    "l2": (origin, la.norm),
    "inf": (math.mean, partial(la.norm, ord=host_math.inf)),
    "meanabs": (origin, math.mean_abs),
    "frommax": (math.amax, partial(la.norm, ord=1)),
}
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(7)
for name, dtype in (("f32", np.float32), ("bf16", ml_dtypes.bfloat16)):
    host = (rng.standard_normal((4, 300000)) * 3 + 50).astype(np.float32).astype(dtype)
    x = krn.tensor(host, device=device)
    for form, (center, scale) in FORMS.items():
        np.save(OUT / f"{form}-{name}.npy", normalize(x, center=center, scale=scale).numpy())
    np.save(OUT / f"softmax-{name}.npy", softmax(x).numpy())
    np.save(OUT / f"logsoftmax-{name}.npy", log_softmax(x).numpy())
    planes = krn.tensor((rng.standard_normal((2, 3, 20000)) + 5).astype(np.float32).astype(dtype), device=device)
    np.save(OUT / f"planes-{name}.npy", normalize(planes, (0, 2), center=math.mean, scale=FORMS["layer"][1]).numpy())
    board = krn.tensor(rng.random((100, 100, 100, 100), dtype=np.float32).astype(dtype), device=device)
    np.save(OUT / f"board-{name}.npy", normalize(board, 3, center=math.mean, scale=FORMS["layer"][1]).numpy())
    del board
logging.info("saved %d outputs in %s", len(list(OUT.iterdir())), OUT)
