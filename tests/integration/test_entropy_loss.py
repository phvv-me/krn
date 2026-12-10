import ml_dtypes
import numpy as np
import pytest

import krn
from krn.lib.cross_entropy import cross_entropy

IGNORE = -100
SHAPES = [(1, 7), (33, 1000), (3, 50_000)]  # the last cuts each row into pieces of 8,192 logits


def reference(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Each row's loss in float64, 0 for an ignored row."""
    wide = logits.astype(np.float64)
    top = wide.max(axis=1)
    summed = np.log(np.exp(wide - top[:, None]).sum(axis=1)) + top
    kept = targets != IGNORE
    return np.where(kept, summed - wide[np.arange(len(wide)), np.where(kept, targets, 0)], 0.0)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_each_reduction_matches_float64_with_ignored_rows_on_every_device(shape: tuple[int, int], kind: type) -> None:
    rng = np.random.default_rng(0)
    logits = (4 * rng.standard_normal(shape)).astype(kind)
    targets = rng.integers(0, shape[1], shape[0]).astype(np.int32)
    targets[1::4] = IGNORE
    want = reference(logits, targets)
    for device in krn.devices():
        x, t = krn.tensor(logits, device=device), krn.tensor(targets, device=device)
        np.testing.assert_allclose(cross_entropy(x, t, reduction="none").numpy(), want, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(cross_entropy(x, t, reduction="sum").numpy(), want.sum(), rtol=1e-5)
        np.testing.assert_allclose(cross_entropy(x, t).numpy(), want.sum() / (targets != IGNORE).sum(), rtol=1e-5)


def test_a_target_outside_the_classes_and_a_mean_of_ignored_rows_are_refused_on_every_device() -> None:
    for device in krn.devices():
        logits = krn.tensor(np.zeros((2, 5), dtype=np.float32), device=device)
        with pytest.raises(ValueError, match="outside the 5 classes"):
            cross_entropy(logits, krn.tensor(np.array([1, 5], dtype=np.int32), device=device))
        with pytest.raises(ZeroDivisionError, match="every target is ignored"):
            cross_entropy(logits, krn.tensor(np.array([IGNORE, IGNORE], dtype=np.int32), device=device))
