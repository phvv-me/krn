"""Each normalization of long lines on the first GPU, saved bit for bit, to compare one tree's affine write with
another's: eight centers and scales over 8 lines of 1,000,000 float32 values, and layer norm over 100⁴.

argv: the `.npz` file the outputs go to, or two such files to count the elements whose bits differ."""

import logging
import math as host_math
import sys
from functools import partial

import numpy as np

import krn
from krn import la, math
from krn.la import normalize, origin

logging.basicConfig(level=logging.INFO, format="%(message)s")
EPS = 1e-5
CASES = {
    "layer norm": (math.mean, partial(math.rms, eps=EPS)),
    "rms norm": (origin, partial(math.rms, eps=EPS)),
    "min-max": (math.amin, math.ptp),
    "l1": (origin, partial(la.norm, ord=1)),
    "l2": (origin, la.norm),
    "largest distance": (math.mean, partial(la.norm, ord=host_math.inf)),
    "mean magnitude": (origin, math.mean_abs),
    "from the maximum": (math.amax, partial(la.norm, ord=1)),
}


def compare(first_path: str, second_path: str) -> None:
    """Log how many elements of each output differ in their bits between two saved runs."""
    with np.load(first_path) as first, np.load(second_path) as second:
        for name in first.files:
            a, b = first[name].view(np.uint32), second[name].view(np.uint32)
            logging.info("%s: %d of %d elements differ", name, int((a != b).sum()), a.size)


def save(path: str) -> None:
    """Run every normalization on the first GPU and save the outputs."""
    device = next(each for each in krn.devices() if each.kind == "gpu")
    rng = np.random.default_rng(6)
    lines = krn.tensor(rng.standard_normal((8, 1_000_000)).astype(np.float32), device=device)
    cube = krn.tensor(rng.random((100, 100, 100, 100)).astype(np.float32), device=device)
    outputs = {name: normalize(lines, center=center, scale=scale).numpy() for name, (center, scale) in CASES.items()}
    outputs["layer norm 100^4"] = normalize(cube, 3, center=math.mean, scale=partial(math.rms, eps=EPS)).numpy()
    np.savez(path, **outputs)
    logging.info("%d outputs to %s", len(outputs), path)


if len(sys.argv) == 3:
    compare(sys.argv[1], sys.argv[2])
else:
    save(sys.argv[1])
