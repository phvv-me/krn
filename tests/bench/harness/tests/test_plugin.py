import json
import platform
import sys
from pathlib import Path
from statistics import median

import pytest

import kbench
from kbench.data import SETS
from kbench.profile import launch_threads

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

STRUCTURED = """
title = "Twice a structured matrix"
seed = 7
structured_input = "x"
structures = ["csr", "nm", "symmetric"]

[calls.numpy]
structures = ["nm", "symmetric"]
otherwise = "NumPy stores no compressed rows"

[sizes.small]
m = 64
k = 128

[inputs.x]
dtype = "float32"
shape = ["m", "k"]
distribution = "uniform"
low = 0.5
high = 1.0

[tolerance]
rtol = 0.0
atol = 0.0

[work]
unit = "FLOP"
ops = "m * k"
bytes = "8 * m * k"
"""

HONEST = """
def twice(x):
    return x * np.float32(2)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(twice)(x))
"""

SHAPED = """
def twice(x):
    return x * np.float32(2)


@setup
def check(data, bench):
    (x,) = data.inputs
    if data.structure == "nm":
        assert (np.count_nonzero(x.reshape(64, 32, 4), axis=2) == 2).all()
    else:
        assert x.shape == (64, 64) and np.array_equal(x, x.T)
    data.pack_ns, data.storage_bytes, data.metadata_bytes = 0, x.nbytes, 0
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


BORROWED = """
from dataclasses import replace
from types import SimpleNamespace

import pytest
from kbench.host import default
from kbench.plugin import DEVICES, Place


class Borrowed(type(default())):
    @property
    def machine(self):
        return replace(super().machine, vendor="another")


@pytest.fixture
def device(cell):
    return cell.place.device


def pytest_configure(config):
    host = Borrowed.__new__(Borrowed)
    host.__dict__.update(default().__dict__)
    config.stash[DEVICES] = (Place(index=0, label="card", device=SimpleNamespace(kind="gpu"), host=host),)
"""

ON_ITS_OWN_CARD = """
from kbench.tensors import best_device, hold, to_numpy


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(to_numpy(bench(lambda v: v + v)(hold(x, best_device()))))
"""


def session(
    pytester: pytest.Pytester,
    version: str,
    *options: str,
    common: str = COMMON,
    language: str = "numpy",
    root: Path | None = None,
) -> tuple[pytest.RunResult, list[dict]]:
    root = root or pytester.mkdir(f"session{len(list(pytester.path.glob('session*')))}")
    folder = root / "X_001_twice"
    folder.mkdir()
    (folder / "common.toml").write_text(common)
    (folder / "common.py").write_text(REFERENCE)
    (folder / f"_{language}.py").write_text(f"import numpy as np\nfrom kbench import setup\n{version}")
    rows = root / "rows.json"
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
    (row,) = rows
    assert row["cyclomatic_implementation"] == row["cyclomatic_kernel"] == 1
    assert row["harness"]["protocol"]["batch_seconds"] == 0.020
    for name in ("warm", "post_batch"):
        calls = row[name + "_samples_ns"]
        assert len(calls) == row["harness"]["protocol"]["warm_calls"]
        assert min(calls) > 0 and median(calls) == row[name + "_ns"]
    assert row["clock_mode"] is None
    assert row["post_batch_clock_mhz"] is None
    assert row["system"] == f"{platform.system()} {platform.release()}"
    assert row["package_sha256"] is None
    batches = row["steady_batch_ns"]
    assert len(batches) == row["harness"]["protocol"]["batches"]
    assert row["steady_calls_per_second"] == pytest.approx(
        1e9 * len(batches) * row["steady_batch_calls"] / sum(batches)
    )
    assert [(row["status"], row["input_sets"], row["harness"]["sets"]) for row in rows] == [("correct", SETS, SETS)]


@pytest.mark.parametrize("version", [CACHED, ACCUMULATED])
def test_a_version_that_returns_an_earlier_output_or_shares_work_across_calls_fails(
    pytester: pytest.Pytester, version: str
):
    result, rows = session(pytester, version)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*AssertionError: input set *"])
    assert [row["status"] for row in rows] == ["failed"]


def test_each_session_draws_its_own_seed_unless_a_campaign_or_one_is_named(pytester: pytest.Pytester):
    named = ((), (), ("--bench-seed=11",), *(("--bench-session=c:" + where,) for where in ("x:1:0", "y:1:1", "x:2:0")))
    seeds = [session(pytester, HONEST, *options)[1][0]["seed"] for options in named]
    assert seeds[0] != seeds[1] and 7 not in seeds and seeds[2] == 11
    assert seeds[3] == seeds[4] != seeds[5]


def test_a_folder_runs_the_structures_it_names_and_a_language_those_it_has_a_call_for(pytester: pytest.Pytester):
    options = (), ("--bench-structure=all",), ("--bench-structure=nm",), ("--bench-structure=ell",)
    ran = [session(pytester, SHAPED, *option, common=STRUCTURED)[1] for option in options]
    every = {
        "csr": "NamedRefusal: unsupported: NumPy stores no compressed rows",
        "nm": "correct",
        "symmetric": "correct",
    }
    assert [{row["structure"]: row["error"] or row["status"] for row in rows} for rows in ran] == [
        every,
        every,
        {"nm": "correct"},
        {},
    ]


def test_a_run_on_the_card_of_another_vendor_fails(pytester: pytest.Pytester):
    torch = pytest.importorskip("torch")
    if not (torch.cuda.is_available() or torch.mps.is_available()):
        pytest.skip("needs a GPU that torch runs on")
    root = pytester.mkdir("placed")
    (root / "conftest.py").write_text(BORROWED)
    _, rows = session(pytester, ON_ITS_OWN_CARD, "--bench-languages=torch", language="torch", root=root)
    ran_on = "nv" if torch.cuda.is_available() else "apple"
    assert [(row["status"], row["error"]) for row in rows] == [
        ("failed", f"ran on a GPU of {ran_on}, expected one of another")
    ]


def test_launch_threads_requires_complete_dimensions():
    assert launch_threads("1024x2x3", "32x4x1") == 1024 * 6 * 128
    assert launch_threads("", "32x4x1") is None
    assert launch_threads("1x1x1", "128x?x1") is None
    assert launch_threads("1x1x0", "32x4x1") is None
