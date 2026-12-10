import json
import os
import shutil
import signal
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import krn
from krn.facts.targets import CPU


@pytest.mark.hardware
@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "worker_signal", [signal.SIGKILL, signal.SIGTERM, None], ids=["killed", "terminated", "watchdog"]
)
def test_sweep_preserves_worker_failure_and_honors_termination(
    tmp_path: Path, worker_signal: signal.Signals | None
) -> None:
    bench = Path(__file__).resolve().parents[1] / "bench"
    target = next(device.target.arch for device in krn.devices() if isinstance(device.target, CPU))
    stop = f"os.kill(os.getpid(), {int(worker_signal)})" if worker_signal else "os._exit(os.EX_TEMPFAIL)"
    interrupted = tmp_path / "interrupted"
    (tmp_path / "signal_worker.py").write_text(
        "import os\nfrom pathlib import Path\n"
        f"interrupted = Path({str(interrupted)!r})\n"
        "def pytest_runtest_setup(item):\n"
        "    if 'flash_prefill-' in item.nodeid and not interrupted.exists():\n"
        "        interrupted.write_text(item.nodeid)\n"
        "    if interrupted.exists() and interrupted.read_text() == item.nodeid:\n"
        f"        {stop}\n"
    )
    receipts = tmp_path / "receipts"
    result = subprocess.run(
        [
            sys.executable,
            str(bench / "run.py"),
            "--bench-operation=Attention",
            "--bench-set=batch=1,heads=1,queries=1,keys=2,width=64",
            "--bench-languages=krn",
            "--bench-no-lock",
            f"--bench-places={target}",
            f"--bench-json={receipts}/",
            "-m",
            "float16 or float32",
            "-p",
            "signal_worker",
        ],
        cwd=bench,
        env=os.environ | {"PYTHONPATH": os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", "")))},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == (128 + worker_signal if worker_signal else os.EX_TEMPFAIL), (
        result.stderr + result.stdout
    )
    rows = [r for p in receipts.glob("*.json") for r in json.loads(p.read_bytes())]
    if worker_signal == signal.SIGTERM:
        assert "Running flash_attention / flash_decode" not in result.stderr and not rows
    else:
        other = "float32" if "-float16-" in interrupted.read_text() else "float16"
        assert {(r["example"], r["dtype"], r["status"]) for r in rows} == {
            ("flash_prefill", other, "correct"),
            ("flash_decode", "float16", "correct"),
            ("flash_decode", "float32", "correct"),
        }, result.stderr
        assert len(rows) == 3


@pytest.mark.hardware
@pytest.mark.timeout(240)
def test_resume_keeps_distinct_cpu_allocations_even_at_the_same_core_count(tmp_path: Path) -> None:
    affinity = getattr(os, "sched_getaffinity", None)
    taskset = shutil.which("taskset")
    if affinity is None or taskset is None or len(allowed := sorted(affinity(0))) < 2:
        pytest.skip("requires two selectable Linux CPUs")
    bench = Path(__file__).resolve().parents[1] / "bench"
    receipts = tmp_path / "receipts"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-c",
        str(bench / "pytest.ini"),
        str(bench / "GM_06_conv1d/_krn.py"),
        "-m",
        "float32 and cpu",
        "--bench-set=n=1",
        f"--bench-json={receipts}/",
        "--bench-resume",
    ]
    for i, core in enumerate([allowed[0], allowed[1], allowed[0]]):
        result = subprocess.run(
            [taskset, "-c", str(core), *command],
            cwd=tmp_path,
            env=os.environ | {"MB_CHECKPOINT": str(tmp_path / "checkpoint")},
            check=True,
            capture_output=True,
            text=True,
            timeout=70,
        )
        assert ("Resumed 1 verified" in result.stdout) == (i == 2), result.stdout
    rows = [row for file in receipts.glob("*.json") for row in json.loads(file.read_bytes())]
    assert len(rows) == 2 and all(row["status"] == "empty" for row in rows)
    assert {tuple(row["cpu_allocation"]["affinity"]) for row in rows} == {(allowed[0],), (allowed[1],)}
    assert len({row["resume_sha256"] for row in rows}) == 2


@pytest.mark.hardware
@pytest.mark.timeout(120)
def test_selecting_a_ladder_rung_or_fixed_size_in_individual_folders() -> None:
    bench = Path(__file__).resolve().parents[1] / "bench"
    target = next(device.target.arch for device in krn.devices() if isinstance(device.target, CPU))
    for folder, size in (("A1_atomic_histogram", "small"), ("GM_01_vector_add", "set:n=10")):
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-c",
                str(bench / "pytest.ini"),
                str(bench / folder),
                "--leaderboard",
                "--collect-only",
                "--bench-languages=krn",
                f"--bench-places={target}",
                "-m",
                "native and native_dtype and (size_10 or fixed_size)",
            ],
            cwd=bench,
            capture_output=True,
            text=True,
            check=True,
            timeout=45,
        )
        assert [line for line in run.stdout.splitlines() if "::" in line] == [
            f"{folder}/_krn.py::check[{size}-{target}]"
        ]


@pytest.mark.hardware
@pytest.mark.timeout(120)
def test_collecting_the_leaderboard_contains_only_the_configured_cells() -> None:
    bench = Path(__file__).resolve().parents[1] / "bench"
    target = next(device.target.arch for device in krn.devices() if isinstance(device.target, CPU))
    profile = tomllib.loads((bench / "leaderboard.toml").read_text())
    expected = set()
    for manifest in bench.glob("*/common.toml"):
        base = tomllib.loads(manifest.read_text())
        for name, override in base.get("problems", {"": {}}).items():
            case = base | override
            inputs = base.get("inputs", {}) | override.get("inputs", {})
            operand = next(iter(inputs))
            native = (base.get("inputs", {}).get(operand, {}) | inputs[operand])["dtype"]
            formats = [native] if case.get("native_only") else profile["formats"]
            sizes = (
                [case["fixed_size"]]
                if case.get("fixed_size")
                else [
                    "set:" + ",".join(f"{axis}={extent}" for axis in case["decade_axes"]) for extent in profile["sizes"]
                ]
            )
            for dtype in formats:
                for size in sizes:
                    label = "-".join(filter(None, (name, size, dtype if dtype != native else "", target)))
                    expected.add((manifest.parent.name, label))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(bench / "pytest.ini"),
            str(bench),
            "--collect-only",
            "--bench-languages=krn",
            f"--bench-places={target}",
        ],
        cwd=bench,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    ids = [line for line in result.stdout.splitlines() if "::" in line]
    assert len(ids) == len(expected)
    actual = set()
    for node in ids:
        entry, _, arguments = node.partition("::")
        _, bracket, label = arguments.partition("[")
        assert Path(entry).name == "_krn.py" and bracket and label.endswith("]"), node
        actual.add((Path(entry).parent.name, label[:-1]))
    assert actual == expected


@pytest.mark.hardware
@pytest.mark.timeout(180)
def test_attention_dimensions_select_the_same_cells_through_pytest_and_the_sweep() -> None:
    bench = Path(__file__).resolve().parents[1] / "bench"
    target = next(device.target.arch for device in krn.devices() if isinstance(device.target, CPU))
    options = [
        "--bench-operation=Attention",
        "--bench-set=keys=65",
        "--bench-languages=krn",
        f"--bench-places={target}",
        "-m",
        "float32",
        "--collect-only",
    ]
    direct = [sys.executable, "-m", "pytest", "-c", str(bench / "pytest.ini"), str(bench)]
    sweep = [sys.executable, str(bench / "run.py")]
    for command in (direct, sweep):
        run = subprocess.run([*command, *options], cwd=bench, capture_output=True, text=True, timeout=75, check=True)
        ids = [line for line in run.stdout.splitlines() if "::" in line]
        assert sorted(ids) == [
            f"flash_attention/_krn.py::check[{problem}-set:keys=65-{target}]"
            for problem in ("flash_decode", "flash_prefill")
        ]
    empty = subprocess.run([*sweep, *options, "--shard=3/4"], cwd=bench, capture_output=True, text=True, timeout=20)
    assert empty.returncode and "shard 3/4 has no cases" in empty.stderr
    negative = subprocess.run(
        [*direct, *options, "--bench-problem=flash_decode", "--bench-set=keys=-1"],
        cwd=bench,
        capture_output=True,
        text=True,
        timeout=75,
    )
    assert negative.returncode and "size overrides must be nonnegative" in negative.stdout + negative.stderr


@pytest.mark.hardware
@pytest.mark.timeout(240)
def test_recorded_presets_select_the_input_dtype_and_resume_only_the_same_shape_and_seed(tmp_path: Path) -> None:
    bench = Path(__file__).resolve().parents[1] / "bench"
    first = tmp_path / "first"
    retry = tmp_path / "retry"
    first.mkdir()
    retry.mkdir()

    def run(*options: str, directory: Path = first) -> str:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-c",
                str(bench / "pytest.ini"),
                str(bench / "GM_06_conv1d/_krn.py"),
                "-m",
                "float32 and cpu",
                "--bench-no-lock",
                "--bench-json=receipts/",
                *options,
            ],
            cwd=directory,
            env=os.environ | {"MB_CHECKPOINT": str(tmp_path / "checkpoint")},
            capture_output=True,
            text=True,
            timeout=50,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("--bench-set=n=1")
    [receipt] = (first / "receipts").glob("*.json")
    before = receipt.read_bytes()
    [row] = json.loads(before)
    assert row["status"] == "empty" and row["empty_shape"] == [0] and row["resume_sha256"]
    assert "Resumed 1 " in run("--bench-set=n=1", "--bench-resume")
    assert "Resumed 1 " not in run("--bench-size=small", "--bench-resume", "--collect-only", directory=retry)
    assert "Resumed 1 " not in run(
        "--bench-set=n=1", "--bench-seed=7", "--bench-resume", "--collect-only", directory=retry
    )
    assert not (retry / "receipts").exists()
    assert "Resumed 1 " in run("--bench-set=n=1", "--bench-resume", directory=retry)
    [restored] = (retry / "receipts").glob("*.json")
    assert restored.name == receipt.name and restored.read_bytes() == receipt.read_bytes() == before
    run("--bench-size=small", directory=tmp_path)
    run("--bench-size=small", "--bench-run-seconds=12", directory=tmp_path)
    default_budget = tomllib.loads((bench / "leaderboard.toml").read_text())["run_seconds"]
    rows = [row for path in (tmp_path / "receipts").glob("*.json") for row in json.loads(path.read_bytes())]
    assert {row["harness"]["protocol"]["run_seconds"] for row in rows} == {default_budget, 12}
