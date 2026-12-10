"""Whether two folders of saved outputs hold the same bytes, file by file.

argv: the two folders."""

import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
before, after = map(Path, sys.argv[1:3])
for path in sorted(before.glob("*.npy")):
    a, b = np.load(path), np.load(after / path.name)
    same = a.shape == b.shape and a.tobytes() == b.tobytes()
    differ = 0 if same else int(np.count_nonzero(a.view(np.uint8) != b.view(np.uint8)))
    logging.info("%-20s %s", path.name, "identical" if same else f"DIFFERS in {differ} bytes")
