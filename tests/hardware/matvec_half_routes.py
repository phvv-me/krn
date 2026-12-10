"""Where the error of a float16 matrix-vector product with a float32 result comes from on this GPU, at depth 100,000:
krn's plan (cuBLASLt first in the static order), the same with the repeatable contract that allows no split reduction,
and krn's own kernel. Each line is the largest absolute error against float64 on the same inputs, and the largest in
units of kbench's float16 tolerance. cuBLASLt's own call on these inputs (the same seed, matrix then vector) is the
first line of `roadmap/upstream/nv-cublaslt-half-matvec-hopper/repro.py` at this depth."""

import logging
import sys

import numpy as np

import krn
from krn import Lib, T, configure, lib
from krn.compiler.contract import Reproducibility
from krn.compiler.resolve import OperationRequirement

ROWS, DEPTH, RTOL = 4096, int(sys.argv[1]) if len(sys.argv) > 1 else 100_000, 1e-3

logging.basicConfig(level=logging.INFO, format="%(message)s")
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
left, right = (rng.uniform(-1, 1, shape).astype(np.float16) for shape in ((ROWS, DEPTH), (DEPTH, 1)))
wide = left.astype(np.float64) @ right.astype(np.float64)


def _report(route: str, got: np.ndarray) -> None:
    """Log the error of `got`, the (ROWS, 1) result of `route`, against the float64 product."""
    error = np.abs(got.astype(np.float64) - wide)
    logging.info(
        "ROUTE %s: max abs error %.2e, worst %.2f tolerances",
        route,
        error.max(),
        (error / (1e-4 + RTOL * np.abs(wide))).max(),
    )


def _planned(requirement: OperationRequirement | None = None) -> np.ndarray:
    """krn's planned product as one float32 column, under `requirement` or the default contract."""
    a, x = (krn.tensor(v, device=device) for v in (left, right))
    out = krn.empty((ROWS, 1), dtype=T.f32, device=device)
    return lib.plan_matmul(a, x, out=out, requirement=requirement)().numpy()


_report("krn plan", _planned())
_report("krn plan, repeatable", _planned(OperationRequirement(reproducibility=Reproducibility.REPEATABLE)))
with configure(lib=Lib(matmul="ours")):
    _report("krn plan, ours", _planned())
