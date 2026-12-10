"""Every working example is a test: it runs as a user runs it, in a fresh interpreter from an empty directory, and
reports the device it ran on. A script runs as `python <file>`, a notebook through `tests.helpers.notebook_run`. A run
must exit 0 and print a `[device <arch>]` line, except a capture-only example, which prints `[capture]` lines alone.

The one device-free row reads the header each example states: a title, `Milestone`, `Topics` and `Needs`, where every
need names an example that exists. It also checks the numbering: numbers are unique across `working/` and `planned/`,
and a name reads `NNN_<group>_<words>` with the group the hundreds digit names. Planned sketches in Markdown carry no
header and are checked by name only.
"""

import ast
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import krn

from ..conftest import EXAMPLE_ROOT
from ..helpers.notebook_run import read_notebook

WORKING = EXAMPLE_ROOT
PLANNED = EXAMPLE_ROOT.parent / "planned"
GROUPS = (
    "baseline",
    "language",
    "numerics",
    "diagnostics",
    "threads",
    "tiles",
    "dense",
    "workloads",
    "launch",
    "debugging",
)
HOST_ONLY = {  # the examples that run no kernel on a device, by the tag their report holds instead
    "008_baseline_import_krn_in_a_fresh_interpreter.py": "[inspect]",
    "022_baseline_catalog_spellings_and_float_selectors.py": "[inspect]",
    "027_baseline_family_audit_picks_and_refuses_ties.py": "[inspect]",
    "305_diagnostics_read_compile_errors.py": "[capture]",
    "315_diagnostics_render_errors_with_rich.py": "[capture]",
    "808_launch_import_surface_in_a_fresh_interpreter.py": "[inspect]",
}
TIMEOUT = 840  # seconds per example, under the row's pytest timeout
NAME = re.compile(r"(\d{3})_([a-z]+)_[a-z0-9_]+\.(py|ipynb|md)")
FIELD = re.compile(r"^(Milestone|Topics|Needs): (.+)$", re.MULTILINE)
DEVICE_LINE = re.compile(r"^\[device ", re.MULTILINE)
RUNNABLE = [*sorted(WORKING.glob("[0-9][0-9][0-9]_*.py")), *sorted(WORKING.glob("[0-9][0-9][0-9]_*.ipynb"))]


def header(path: Path) -> str:
    """The text that states an example's header: its docstring, or the first cell of a notebook."""
    if path.suffix == ".ipynb":
        return read_notebook(path).cells[0].source
    return ast.get_docstring(ast.parse(path.read_text())) or ""


def problems(path: Path, stems: set[str]) -> list[str]:
    """Each rule of the name and the header that `path` breaks, in words that name the file."""
    found = []
    match = NAME.fullmatch(path.name)
    if match is None or GROUPS[int(match[1][0])] != match[2]:
        found.append(f"{path.name}: the name is not NNN_<group>_<words> with the group its hundreds digit names")
    if path.suffix == ".md":
        return found
    text = header(path)
    fields = dict(FIELD.findall(text))
    if not text.strip():
        found.append(f"{path.name}: no title")
    found += [f"{path.name}: no {field} line" for field in ("Milestone", "Topics", "Needs") if field not in fields]
    if not fields.get("Milestone", "0").isdigit():
        found.append(f"{path.name}: Milestone is not a number")
    needs = fields.get("Needs", "none")
    if needs != "none":
        found += [f"{path.name}: needs {need}, which is no example" for need in needs.split(", ") if need not in stems]
    return found


def _command(example: Path, config: pytest.Config) -> list[str]:
    target = config.getoption("krn_target")
    if example.suffix == ".py" and target is None:
        return [sys.executable, str(example)]
    runner = "example_launch" if example.suffix == ".py" else "notebook_run"
    command = [sys.executable, "-m", f"tests.helpers.{runner}", str(example), "--hardware"]
    return [*command, "--target", target] if target else command


def test_every_example_states_its_header_and_its_number() -> None:
    """The device-free row: the names, headers, needs and numbers of the working and planned examples."""
    files = [
        path
        for folder in (WORKING, PLANNED)
        for path in sorted(folder.iterdir())
        if path.is_file() and not path.name.startswith(".")
    ]
    stems = {path.stem for path in files}
    numbers = Counter(match[1] for path in files if (match := NAME.fullmatch(path.name)))
    found = [problem for path in files for problem in problems(path, stems)]
    found += [f"number {number} is used {count} times" for number, count in numbers.items() if count > 1]
    assert not found, "\n".join(found)


@pytest.mark.hardware
@pytest.mark.requires(backend="cuda")
@pytest.mark.timeout(TIMEOUT + 60)
@pytest.mark.parametrize("example", RUNNABLE, ids=lambda path: path.name)
def test_the_example_runs_on_a_card(example: Path, tmp_path: Path, pytestconfig: pytest.Config) -> None:
    """Run one example as a user does, from an empty directory, and read the device its report names."""
    command = _command(example, pytestconfig)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    environment.pop(
        "PYTHONBREAKPOINT", None
    )  # the session sets it to 0; a `breakpoint()` in an example keeps its default
    done = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=environment,
        stdin=subprocess.DEVNULL,
        timeout=TIMEOUT,
        check=False,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-2500:]
    assert DEVICE_LINE.search(output) or HOST_ONLY.get(example.name, "[device ") in output, output[-2500:]


CAPSTONES = [path for path in RUNNABLE if path.name[:3] in {"000", "005", "010", "015", "300"}]
DEVICE_TAG = re.compile(r"^\[device (\w+)\]", re.MULTILINE)


@pytest.mark.hardware
@pytest.mark.parametrize("example", CAPSTONES, ids=lambda path: path.name)
def test_the_capstone_runs_on_this_machine(example: Path, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """Run one capstone as a user does on this machine, and write its receipt at level device on the device its report
    names; the receipt plugin matches that arch to the devices `krn.devices()` lists."""
    request.node.add_marker(pytest.mark.receipt(case=f"example-{example.name[:3]}", level="device"))
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    environment.pop("PYTHONBREAKPOINT", None)
    done = subprocess.run(
        _command(example, request.config),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=environment,
        stdin=subprocess.DEVNULL,
        timeout=TIMEOUT,
        check=False,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-2500:]
    tag = DEVICE_TAG.search(output)
    assert tag, output[-2500:]
    arch = tag[1]
    if any(device.target.arch == arch and device.target.vendor == "cpu" for device in krn.devices()):
        pytest.skip(
            f"the example ran on the CPU ({arch}): a device receipt needs an accelerator, and there is no cpu level"
        )
    request.node.user_properties.append(("krn.device", arch))
