"""Correctness folder F4 in krn: each float32 subnormal copied and multiplied by two, one kernel for both signs. A copy
keeps every bit. The product follows the target's documented denormal policy (its facts, rule 20). Where the facts say
mul flushes nothing, the check is exact IEEE and a plain pass. Where they say it flushes, the expectation is the
documented flush (subnormal operands read as zero, subnormal results flushed to zero), and the item is a quirk: skipped
with that name, never a plain pass. A flush the facts do not declare stays red. The multiplier is two, not one, because
a multiply by one can be folded away and never reach the hardware."""

import numpy as np
import pytest
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.facts.targets import Flush

SMALLEST_NORMAL = 2.0**-126


@kernel
def scale(x: Vector[T.f32], copied: Vector[T.f32], scaled: Vector[T.f32]) -> None:
    for i in items(x):
        copied[i] = x[i]
        scaled[i] = x[i] * 2.0


def documented_product(exact: np.ndarray, flushes: Flush) -> np.ndarray:
    """The product of each subnormal under the target's flush flags: zero when its operand is flushed, else the exact
    product with its subnormal result flushed when the result is flushed."""
    if Flush.INPUT in flushes:
        return np.zeros_like(exact)
    if Flush.OUTPUT in flushes:
        return np.where(np.abs(exact) < SMALLEST_NORMAL, 0.0, exact)
    return exact


def _scale(sources, outs, device):
    with device:
        for x, (copied, scaled) in zip(sources, outs, strict=True):
            scale(x, copied, scaled)


@setup
def check(data, bench, device):
    positive, negative = data.inputs
    n = positive.size
    sources = [krn.tensor(codes.view(np.float32), device=device) for codes in (positive, negative)]
    outs = [tuple(krn.empty(n, dtype=T.f32, device=device) for _ in range(2)) for _ in sources]
    bench(_scale)(sources, outs, device)
    actual = np.stack([np.asarray(column.numpy(), np.float64) for pair in outs for column in pair], axis=1)
    flushes = (device.target.denormal_flushes or {}).get("mul", Flush(0))
    if not flushes:
        data.check(actual)
        return
    expected = data.expected.copy()
    expected[:, [1, 3]] = documented_product(expected[:, [1, 3]], flushes)
    np.testing.assert_array_equal(actual, expected, err_msg=f"documented flush of mul on {device}")
    pytest.skip(
        f"quirk: {device.target.arch} flushes float32 subnormals in mul ({flushes!r}); the copy is exact and the "
        "product is the documented flush on every pattern of both signs"
    )
