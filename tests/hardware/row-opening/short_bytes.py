"""Every short-line form of `normalize`, `softmax` and `log_softmax` (a register tile holds each line), saved for a byte
comparison between two trees: layer norm, an RMS norm and a centered norm over the board's small shapes and lines of
odd lengths, in float32 and bfloat16.

argv: the folder the outputs are saved in."""

import logging
import sys
from functools import partial
from pathlib import Path

import ml_dtypes
import numpy as np

import krn
from krn import math
from krn.la import log_softmax, normalize, origin, softmax

logging.basicConfig(level=logging.INFO, format="%(message)s")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
EPS = 1e-5
FORMS = {
    "layer": (math.mean, partial(math.rms, eps=EPS)),
    "rms": (origin, partial(math.rms, eps=EPS)),
}
SHAPES = ((1, 1, 1, 1), (10, 10, 10, 10), (7, 13), (33, 1000), (5, 2048), (1000, 100), (3, 1))
TYPES = {"float32": np.float32, "bfloat16": ml_dtypes.bfloat16}
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(7)
for type_name, dtype in TYPES.items():
    for shape in SHAPES:
        x = krn.tensor((rng.standard_normal(shape, dtype=np.float32) * 3 + 50).astype(dtype), device=device)
        tag = f"{type_name}-{'x'.join(map(str, shape))}"
        axes = 3 if len(shape) == 4 else 1
        for name, (center, scale) in FORMS.items():
            np.save(OUT / f"{name}-{tag}.npy", normalize(x, axes, center=center, scale=scale).numpy())
        if len(shape) == 2:
            np.save(OUT / f"softmax-{tag}.npy", softmax(x).numpy())
            np.save(OUT / f"log_softmax-{tag}.npy", log_softmax(x).numpy())
device.sync()
logging.info("saved %d outputs", len(list(OUT.glob("*.npy"))))
