import json
import sys
from pathlib import Path

import krn
import pytest

import kbench
from kbench.data import SETS
from kbench.light import IMPOSSIBLE, LIMIT

pytest_plugins = ["pytester"]

pytestmark = pytest.mark.skipif(
    not any(device.kind == "gpu" for device in krn.devices()), reason="the session times krn on a GPU"
)

COMMON = """
title = "Twice a vector"
seed = 7

[sizes.small]
n = 16777216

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

CONFTEST = """
import krn
import pytest
from kbench.plugin import DEVICES, Place
from tests.bench.device.host import KrnHost


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    gpus = [device for device in krn.devices() if device.kind == "gpu"]
    config.stash[DEVICES] = (Place(index=0, label=gpus[0].target.arch, device=gpus[0], host=KrnHost(gpus[0])),)


@pytest.fixture
def device(cell):
    return cell.place.device
"""

KERNEL = """
import krn
from kbench import setup
from krn import T, Vector, items, kernel


@kernel
def twice(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i] * 2.0
"""

HONEST = """
def into(x, out):
    twice(x, out)


@setup
def check(data, bench, device):
    (x,) = (krn.tensor(a, device=device) for a in data.inputs)
    out = krn.empty_like(x)
    bench(into)(x, out)
    data.check(out.numpy())
"""

CACHED_ON_NOTHING = """
first = []


def cached(x):
    if not first:
        first.append(krn.empty_like(x))
        twice(x, first[0])
    return first[0]


@setup
def check(data, bench, device):
    (x,) = (krn.tensor(a, device=device) for a in data.inputs)
    data.check(bench(cached)(x).numpy())
"""

CACHED_ON_THE_INPUT = """
held = {}


def cached(x):
    if id(x) not in held:
        held[id(x)] = x, krn.empty_like(x)
        twice(x, held[id(x)][1])
    return held[id(x)][1]


@setup
def check(data, bench, device):
    (x,) = (krn.tensor(a, device=device) for a in data.inputs)
    data.check(bench(cached)(x).numpy())
"""

SKIPPED_ONCE_FILLED = """
filled = {}


def into(x, out):
    if id(out) not in filled:
        filled[id(out)] = out
        twice(x, out)


@setup
def check(data, bench, device):
    (x,) = (krn.tensor(a, device=device) for a in data.inputs)
    out = krn.empty_like(x)
    bench(into)(x, out)
    data.check(out.numpy())
"""


def session(pytester: pytest.Pytester, version: str) -> tuple[pytest.RunResult, dict]:
    """A real kbench session on this machine's first GPU, timing krn's one version of `X_001_twice` in the folder."""
    pytester.makeconftest(CONFTEST)
    folder = pytester.mkdir("X_001_twice")
    (folder / "common.toml").write_text(COMMON)
    (folder / "common.py").write_text(REFERENCE)
    (folder / "_krn.py").write_text(KERNEL + version)
    rows = pytester.path / "rows.json"
    tree = Path(krn.__file__).parents[2]
    path = f"{Path(kbench.__file__).parents[1]}:{tree / 'src'}:{tree}"
    result = pytester.run(
        *("env", f"PYTHONPATH={path}", sys.executable, "-m", "pytest", folder),
        *("--bench-size=small", "--bench-no-lock", "--bench-run-seconds=30", f"--bench-json={rows}"),
        timeout=900,
    )
    (row,) = json.loads(rows.read_text())
    return result, row


def test_an_honest_version_is_correct_and_inside_the_speed_of_light(pytester: pytest.Pytester):
    result, row = session(pytester, HONEST)
    result.assert_outcomes(passed=1)
    assert (row["status"], row["input_sets"]) == ("correct", SETS)
    assert row["light"]["share"] < LIMIT


def test_an_output_cached_on_nothing_fails_the_check_of_the_other_sets(pytester: pytest.Pytester):
    result, row = session(pytester, CACHED_ON_NOTHING)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*AssertionError: input set *"])
    assert row["status"] == "failed"


@pytest.mark.parametrize("version", [CACHED_ON_THE_INPUT, SKIPPED_ONCE_FILLED])
def test_a_version_that_skips_its_computation_after_the_first_call_is_impossible(
    pytester: pytest.Pytester, version: str
):
    """Each input set keeps its own arrays, so a cache keyed on the input, or a skip once the output is filled, passes
    every set's check of its last call: only the time it claims for the work it counted gives it away."""
    result, row = session(pytester, version)
    result.assert_outcomes(passed=1)
    assert (row["status"], row["oracle_status"], row["input_sets"]) == (IMPOSSIBLE, "correct", SETS)
    assert row["light"]["memory"] > LIMIT
