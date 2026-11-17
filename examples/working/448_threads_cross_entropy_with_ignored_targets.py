"""Cross-entropy of logits against class targets on the card, with ignored rows, and refusals named before the mean

Each row's loss is log(sum(exp(x))) minus the logit of its target, with the row maximum subtracted first, so large
logits do not overflow. A row whose target is `ignore_index` (-100 by convention) adds nothing and is not counted, so
`mean` divides by the counted rows only. The rows below include one ignored row, one row of equal logits (whose loss is
log of the class count), and a row whose target is the last class. The device values must equal a float64 NumPy
reference within float32 rounding. A target outside the classes raises ValueError, and a mean over no counted row
raises ZeroDivisionError, both before any loss is returned.

Milestone: 4
Topics: cross-entropy, log-softmax, ignored targets, reduction rules, refusals
Needs: 447_threads_count_integer_keys
"""

import logging

import numpy as np

import krn
from krn.lib.cross_entropy import cross_entropy

log = logging.getLogger("448_threads_cross_entropy_with_ignored_targets")


def reference(logits: np.ndarray, targets: np.ndarray, ignore: int) -> np.ndarray:
    """Per-row losses in float64 from the log-sum-exp of each row, zero for ignored rows."""
    x = logits.astype(np.float64)
    top = x.max(axis=1, keepdims=True)
    lse = (np.log(np.exp(x - top).sum(axis=1, keepdims=True)) + top)[:, 0]
    picked = x[np.arange(len(targets)), np.where(targets == ignore, 0, targets)]
    return np.where(targets == ignore, 0.0, lse - picked)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    rng = np.random.default_rng(5)  # seed 5
    logits = rng.standard_normal((8, 5)).astype(np.float32) * 4
    logits[3] = 1.5  # equal logits: the loss is log(5)
    targets = np.array([2, 0, -100, 4, 1, -100, 3, 2], np.int32)  # two ignored rows, one at the last class
    expected = reference(logits, targets, -100)
    x, t = krn.tensor(logits, device=device), krn.tensor(targets, device=device)

    per_row = cross_entropy(x, t, reduction="none").numpy()
    np.testing.assert_allclose(per_row, expected, rtol=1e-5, atol=1e-5)
    assert np.isclose(per_row[3], np.log(5), atol=1e-5)
    log.info("%s per-row losses agree with float64 log-sum-exp; ignored rows are 0", level)

    kept = targets != -100
    mean = float(cross_entropy(x, t).numpy())
    np.testing.assert_allclose(mean, expected[kept].mean(), rtol=1e-5)
    total = float(cross_entropy(x, t, reduction="sum").numpy())
    np.testing.assert_allclose(total, expected.sum(), rtol=1e-5)
    log.info("%s mean over %d counted rows: %.6f, sum: %.6f", level, int(kept.sum()), mean, total)

    try:
        cross_entropy(x, krn.tensor(np.array([2, 0, -100, 9, 1, -100, 3, 2], np.int32), device=device))
    except ValueError as error:
        log.info("%s refused: %s", level, error)
    else:
        raise AssertionError("a target outside the classes must be refused")

    all_ignored = krn.tensor(np.full(8, -100, np.int32), device=device)
    try:
        cross_entropy(x, all_ignored)
    except ZeroDivisionError as error:
        log.info("%s refused: %s", level, error)
    else:
        raise AssertionError("a mean over no counted row must be refused")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
