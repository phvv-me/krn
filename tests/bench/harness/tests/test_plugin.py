import json
import sys
from pathlib import Path

import numpy as np
import pytest

import kbench
from kbench.common import Common
from kbench.data import SETS, Data

pytest_plugins = ["pytester"]

COMMON = """
title = "Twice a vector"
seed = 7

[sizes.small]
n = 1000

[inputs.x]
dtype = "float32"
shape = ["n"]
distribution = "uniform"
low = 0.0
high = 1.0

[tolerance]
rtol = 0.0
atol = 0.0

[work]
unit = "FLOP"
ops = "n"
bytes = "8 * n"
"""

REFERENCE = """
def reference(x):
    return 2.0 * x.astype("float64")
"""

HONEST = """
def twice(x):
    return x * np.float32(2)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(twice)(x))
"""

INTO = """
def twice(x, out):
    np.multiply(x, np.float32(2), out=out)


@setup
def check(data, bench):
    (x,) = data.inputs
    out = np.empty_like(x)
    bench(twice)(x, out)
    data.check(out)
"""

CACHED = """
first = []


def twice(x):
    if not first:
        first.append(x * np.float32(2))
    return first[0]


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(twice)(x))
"""

ACCUMULATED = """
def twice(x, out):
    out += x * np.float32(2)


@setup
def check(data, bench):
    (x,) = data.inputs
    out = np.zeros_like(x)
    bench(twice)(x, out)
    data.check(out)
"""


def session(pytester: pytest.Pytester, version: str, *options: str) -> tuple[pytest.RunResult, list[dict]]:
    folder = pytester.mkdir("X_001_twice")
    (folder / "common.toml").write_text(COMMON)
    (folder / "common.py").write_text(REFERENCE)
    (folder / "_numpy.py").write_text(f"import numpy as np\nfrom kbench import setup\n{version}")
    rows = pytester.path / "rows.json"
    result = pytester.run(
        *("env", f"PYTHONPATH={Path(kbench.__file__).parents[1]}", sys.executable, "-m", "pytest", folder),
        *("--bench-size=small", "--bench-no-lock", "--bench-run-seconds=30", f"--bench-json={rows}", *options),
        timeout=300,
    )
    return result, json.loads(rows.read_text()) if rows.exists() else []


@pytest.mark.parametrize("version", [HONEST, INTO])
def test_an_honest_version_is_timed_over_every_input_set(pytester: pytest.Pytester, version: str):
    result, rows = session(pytester, version)
    result.assert_outcomes(passed=1)
    assert [(row["status"], row["input_sets"], row["harness"]["sets"]) for row in rows] == [("correct", SETS, SETS)]


@pytest.mark.parametrize("version", [CACHED, ACCUMULATED])
def test_a_version_that_returns_an_earlier_output_or_shares_work_across_calls_fails(
    pytester: pytest.Pytester, version: str
):
    result, rows = session(pytester, version)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*AssertionError: input set *"])
    assert [row["status"] for row in rows] == ["failed"]


def test_input_sets_are_drawn_apart_from_the_seed(tmp_path: Path):
    (tmp_path / "common.toml").write_text(COMMON)
    (tmp_path / "common.py").write_text(REFERENCE)
    common = Common.load(tmp_path)
    drawn = [Data(common, "small", index=index).inputs[0] for index in range(SETS)]
    assert all(not np.array_equal(drawn[a], drawn[b]) for a in range(SETS) for b in range(a))
    assert np.array_equal(drawn[0], Data(common, "small").inputs[0])
