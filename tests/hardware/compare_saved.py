"""The elements that differ between the arrays two runs saved under the same names, and their largest gap in ulps.

argv: the two folders."""

import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("compare")
left, right = Path(sys.argv[1]), Path(sys.argv[2])
for path in sorted(left.glob("*.npy")):
    a, b = np.load(path), np.load(right / path.name)
    bits = np.uint16 if a.dtype.itemsize == 2 else np.uint32
    gaps = np.abs(a.view(bits).astype(np.int64) - b.view(bits).astype(np.int64))
    log.info("%s: %d of %d differ, at most %d ulp", path.stem, int(np.count_nonzero(gaps)), a.size, int(gaps.max()))
