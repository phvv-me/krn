"""la.softmax, la.log_softmax and a layer norm on the GPU against NumPy's float64, at lines the widened tile reaches.

argv: ROWSxCOLS shapes, each with an optional `+OFFSET` that every value of its lines carries."""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import la, math

logging.basicConfig(level=logging.INFO, format="%(message)s")
krn.configure(**{"cache.disk": False})
gpu = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(11)


def _softmax(x: np.ndarray) -> np.ndarray:
    """The softmax of each row of a float64 matrix, in float64."""
    weights = np.exp(x - x.max(1, keepdims=True))
    return weights / weights.sum(1, keepdims=True)


def _layer_norm(x: np.ndarray) -> np.ndarray:
    """Each row of a float64 matrix less its mean, over its root mean square with 1e-5 added, in float64."""
    moved = x - x.mean(1, keepdims=True)
    return moved / np.sqrt((moved * moved).mean(1, keepdims=True) + 1e-5)


CASES = {
    "softmax": (la.softmax, _softmax),
    "log_softmax": (la.log_softmax, lambda x: np.log(_softmax(x))),
    "layer_norm": (partial(la.normalize, center=math.mean, scale=partial(math.rms, eps=1e-5)), _layer_norm),
}
failures = 0
for spec in sys.argv[1:]:
    shape, _, offset = spec.partition("+")
    rows, cols = map(int, shape.split("x"))
    values = (rng.standard_normal((rows, cols)) * 4 + float(offset or 0)).astype(np.float32)
    for name, (function, reference) in CASES.items():
        got = function(krn.tensor(values, device=gpu)).numpy().astype(np.float64)
        want = reference(values.astype(np.float64))
        gap = float(np.max(np.abs(got - want) / (np.abs(want) * 1e-5 + 1e-6)))
        failures += gap > 1
        logging.info("%s %s: worst gap %.3f of the tolerance", spec, name, gap)
logging.info("failures %d", failures)
