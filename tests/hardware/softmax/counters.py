"""Nsight Compute's counters of each kernel of one `la.softmax` call, a child process a shape.

argv: ROWSxCOLS shapes; the child takes `once` and one shape."""

import logging
import sys

import numpy as np

import krn
from krn import la
from krn.profile.providers.nv.nsight import counters

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("counters")
if sys.argv[1] == "once":
    krn.configure(**{"cache.disk": False})
    gpu = next(each for each in krn.devices() if each.kind == "gpu")
    rows, cols = map(int, sys.argv[2].split("x"))
    values = np.random.default_rng(3).standard_normal((rows, cols)).astype(np.float32)
    la.softmax(krn.tensor(values, device=gpu)).numpy()
else:
    for shape in sys.argv[1:]:
        for each in counters(sys.executable, __file__, "once", shape):
            log.info("%s: %s", shape, each)
