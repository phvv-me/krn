from contextlib import nullcontext
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from kbench.common import Common
from kbench.data import SETS, Data

COMMON = """
title = "Twice the rows of a matrix"
seed = 7

[sizes.small]
rows = 1000
cols = 4

[check]
batch = "rows"
max_whole_ops = 1

[inputs.x]
dtype = "float32"
shape = ["rows", "cols"]
distribution = "uniform"
low = 0.0
high = 1.0

[tolerance]
rtol = 0.0
atol = 0.0

[work]
unit = "FLOP"
ops = "rows * cols"
bytes = "8 * rows * cols"
"""

REFERENCE = """
def reference(x):
    return 2.0 * x.astype("float64")
"""


def example(folder: Path, common: str = COMMON) -> Common:
    (folder / "common.toml").write_text(common)
    (folder / "common.py").write_text(REFERENCE)
    return Common.load(folder)


def test_input_sets_are_drawn_apart_from_the_seed(tmp_path: Path):
    common = example(tmp_path)
    drawn = [Data(common, "small", index=index).inputs[0] for index in range(SETS)]
    assert all(not np.array_equal(drawn[a], drawn[b]) for a in range(SETS) for b in range(a))
    assert np.array_equal(drawn[0], Data(common, "small").inputs[0])


def test_the_rows_a_check_samples_follow_the_seed_and_the_set(tmp_path: Path):
    common = example(tmp_path)
    sampled = {
        (seed, index): np.arange(1000)[Data(replace(common, seed=seed), "small", index=index).rows].tobytes()
        for seed, index in product((7, 8), range(SETS))
    }
    assert len(set(sampled.values())) == len(sampled)


@pytest.mark.parametrize(
    ("low", "high", "finite", "infinite"),
    ((32750.0, 32765.0, True, True), (30000.0, 30001.0, True, False), (40000.0, 40001.0, False, True)),
)
def test_a_half_near_its_overflow_may_come_out_finite_or_infinite(
    tmp_path: Path, low: float, high: float, finite: bool, infinite: bool
):
    """Twice 32,757 rounds to the largest half or to infinity by one rounding, twice 30,000 and 40,000 do not."""
    ranged = COMMON.replace("low = 0.0\nhigh = 1.0", f"low = {low}\nhigh = {high}")
    common = example(tmp_path, ranged.replace("rtol = 0.0\natol = 0.0", "rtol = 0.001\natol = 0.0"))
    data = Data(common, "small", dtype="float16")
    exact = 2.0 * data.inputs[0].astype(np.float64)
    for output, fits in ((np.minimum(exact, 65504.0), finite), (np.full(exact.shape, np.inf), infinite)):
        with nullcontext() if fits else pytest.raises(AssertionError):
            data.check(output.astype(np.float16))
