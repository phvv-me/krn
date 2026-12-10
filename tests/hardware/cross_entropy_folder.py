"""L1_095_cross_entropy_loss's krn version beside the library's one pass, by `krn.profile.profile_call`.

The folder's version gives each row one thread, which walks the row's 4,096 logits for the log-sum-exp and again for
the class's logit: 646 us at one row on the GH200 against torch's 67 (board 12). `lib.cross_entropy` reads the logits
once with a block a piece of a row, and takes integer classes, so the second form draws each row's class from its
uniform target in one small kernel first, as torch's version does inside its timed call. The third is the folder's
own arithmetic on a `block.tile(1, classes)`, a block a row, which leaves the mapping to the compiler. Each form is
checked against the folder's float64 reference.

argv: the device kind (gpu or cpu), the logits' numpy type, then the rows of each size. Run from a stacked tree's
root with `PYTHONPATH=tests/bench/harness/src:src:.`."""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import Tiles, arange, block, items, kernel, math
from krn import types as T
from krn.lib.cross_entropy import cross_entropy as one_pass_loss
from krn.lib.losses import mean_rows
from krn.profile import profile_call
from tests.bench.L1_loss._krn import cross_entropy_term
from tests.bench.L1_loss.common import cross_entropy

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("cross-entropy-folder")
CLASSES, CALLS, ATOL = 4096, 50, 1e-4


@kernel
def classes_of(targets, labels, classes: int) -> None:
    for row in items(labels):
        labels[row] = math.min((targets[row, 0].to(T.f32) * classes).to(T.i32), T.i32(classes - 1))


def one_pass(logits, targets, labels):
    classes_of(targets, labels, logits.shape[1])
    return one_pass_loss(logits, labels).reshape(1)


@kernel
def tile_losses(logits, targets, losses, classes: int) -> None:
    rows, cols = block.tile(1, classes)
    values = logits[rows, cols].to(T.f32)
    target = targets[rows, slice(0, 1)].to(T.f32).sum()
    label = math.min((target * classes).to(T.i32), T.i32(classes - 1))
    picked = math.where(arange(classes) == label, values, 0.0).sum(axis=1, keepdims=True)
    losses[rows, slice(0, 1)] = values.logsumexp(axis=1, keepdims=True) - picked


def tiles(logits, targets, losses):
    tile_losses(logits, targets, losses, logits.shape[1], launch=Tiles(logits.shape, (1, logits.shape[1])))
    return losses.mean().reshape(1)


kind, element, *sizes = sys.argv[1:]
device = next(each for each in krn.devices() if each.kind == kind)
for rows in map(int, sizes):
    rng = np.random.default_rng(rows)
    host = rng.uniform(-1, 1, (rows, CLASSES)).astype(element)
    drawn = rng.uniform(0, 1, (rows, 1)).astype(element)
    wanted = cross_entropy(host, drawn[:, 0])
    logits, targets = krn.tensor(host, device=device), krn.tensor(drawn, device=device)
    parts = krn.empty(rows, dtype=T.f32, device=device)
    labels = krn.empty(rows, dtype=T.i32, device=device)
    forms = {
        "a thread a row": partial(mean_rows, logits, targets, parts, term=partial(cross_entropy_term, classes=CLASSES)),
        "one pass": partial(one_pass, logits, targets, labels),
        "a block a row": partial(tiles, logits, targets, krn.empty((rows, 1), dtype=T.f32, device=device)),
    }
    for name, call in forms.items():
        error = float(np.abs(call().numpy().astype(np.float64) - wanted).max())
        verdict = "right" if error <= ATOL else f"WRONG by {error:.3g}"
        label = f"{name}, {element} rows={rows} on {device} ({verdict})"
        log.info("\n".join(profile_call(call, device=device, label=label, calls=CALLS).lines(3)))
