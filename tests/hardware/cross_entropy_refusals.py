"""L1_095_cross_entropy_loss's krn version on a target its checked conversion must refuse, by the error it raises.

The row's class is `(target * classes).to(T.i32)`, a checked conversion of a value the row reads through a tile of
one element. Mapped a block a row (tests/hardware/held-tile-rows.diff), every thread of the block holds that value,
so the launch must still raise the one bare error a thread a row raised: a ValueError for a target that is not a
number and an OverflowError for one past the int32 range, whichever row holds it.

argv: the device kind (gpu or cpu). Run from a stacked tree's root with `PYTHONPATH=tests/bench/harness/src:src:.`."""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import types as T
from krn.lib.losses import mean_rows
from tests.bench.L1_loss._krn import cross_entropy_term

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("cross-entropy-refusals")
CLASSES = 4096
CASES = ((1, 0, np.nan), (1000, 0, np.nan), (1000, 617, np.nan), (1000, 999, 1e12), (1000, 3, -1e12))

device = next(each for each in krn.devices() if each.kind == sys.argv[1])
rng = np.random.default_rng(0)
for rows, bad, value in CASES:
    drawn = rng.uniform(0, 1, (rows, 1)).astype(np.float32)
    drawn[bad, 0] = value
    logits = krn.tensor(rng.uniform(-1, 1, (rows, CLASSES)).astype(np.float32), device=device)
    targets = krn.tensor(drawn, device=device)
    parts = krn.empty(rows, dtype=T.f32, device=device)
    wanted = ValueError if np.isnan(value) else OverflowError
    try:
        mean_rows(logits, targets, parts, term=partial(cross_entropy_term, classes=CLASSES)).numpy()
        verdict = "WRONG, no error"
    except (ArithmeticError, ValueError) as refused:
        verdict = f"{'right' if type(refused) is wanted else 'WRONG'}, {type(refused).__name__}: {refused}"
    log.info("rows=%d target[%d]=%s on %s: %s", rows, bad, value, device, verdict)
