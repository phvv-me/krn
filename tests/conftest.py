import ast
import re
import sys
import sysconfig
from collections.abc import Generator
from pathlib import Path

import pytest
from _pytest.terminal import TerminalReporter

from krn import host
from krn._internals.driver import CUDAError
from krn._internals.nv import backend as nv_backend
from krn.errors import FormNotImplemented
from krn.runtime import settings as settings_state
from tests.helpers.comments import comments, sources

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
BENCH = TESTS / "bench"
SUITES = frozenset({"bench", "examples", "integration"})
STICKY_EXIT = 70
C_FAMILY = frozenset({".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".metal", ".cl"})
C_SOURCE = re.compile(
    "|".join(
        [
            *map(re.escape, ("#include", "__global__", 'extern "C"', "__kernel", "#pragma", "metal::", "atomicAdd")),
            *map(re.escape, ("__atomic_fetch", "atomic_fetch", "__shfl", "__syncthreads", "device atomic")),
            r"(?<!\w)kernel void",
            r"(?<!\w)fast::",
            r"(?<!\w)simd_\w+\(",
        ]
    )
)
FAKE = re.compile(
    r"unittest\.mock|MagicMock|pytest_subprocess|monkeypatch\.setattr\(\s*[\"']?krn|krn\.emulat|build_kernel"
    r"|class\s+\w*CPUDevice\b|class\s+\w+\s*\(\s*[\w.]*CPUDevice\b|(?:monkeypatch|mock|patch)\w*[.(].*CPUDevice"
)
HEADER_WRAPPERS = ROOT / "src" / "krn" / "_internals" / "nv" / "header_link.py"


def pytest_sessionstart(session: pytest.Session) -> None:
    """Refuse the session when a test sits outside the three suites, a suite holds a fake, or C-family source is in the
    tree (owner rules of 2026-11-06 and 2026-11-07: no unit tests, no fakes, no C).

    The leaderboard holds other projects' code, so the fake scan reads the suites of krn's own tests alone."""
    stray = [p for p in TESTS.rglob("test_*.py") if p.relative_to(TESTS).parts[0] not in SUITES]
    stray += [p for p in TESTS.rglob("conftest.py") if p.parent not in (TESTS, BENCH)]
    fakes = [p for p in sorted((TESTS / "integration").rglob("*.py")) if FAKE.search(p.read_text())]
    sources = [
        p
        for tree in ("src", "tests", "examples")
        for p in sorted((ROOT / tree).rglob("*"))
        if p.suffix in C_FAMILY and p.is_file() and not _hidden(p)
    ]
    trees = [(p, ast.parse(p.read_text())) for p in sorted((ROOT / "src").rglob("*.py")) if not _hidden(p)]
    strings = [
        f"{p.relative_to(ROOT)}: {node.value[:40]!r}"
        for p, tree in trees
        if p != HEADER_WRAPPERS
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and C_SOURCE.search(node.value)
    ]
    if offending := [*map(str, (*stray, *fakes, *sources)), *strings]:
        raise pytest.UsageError(
            "krn has no unit tests, fakes or C source (owner rules, 2026-11-06 and 2026-11-07): test files belong in "
            f"tests/examples, tests/integration or tests/bench. Offending: {offending}"
        )
    if untyped := [f"{p.relative_to(ROOT)}:{line}" for p, tree in trees for line in _objects(tree)]:
        raise pytest.UsageError(
            "no annotation is `object` (owner, 2026-12-19), which says nothing of a value: name its type, or a type "
            f"parameter where any will do: {untyped}"
        )
    if foreign := [
        str(p.relative_to(ROOT)) for p, _ in trees if re.search(r"\bNamedTuple\b|\bpydantic\b", p.read_text())
    ]:
        raise pytest.UsageError(
            "krn's value types are `@value` (rule 3 of CONTRIBUTING.md), never a NamedTuple or a pydantic model: "
            f"{foreign}"
        )
    if written := _comments():
        raise pytest.UsageError(
            "the only comments are `TODO` and `FIXME` (owner, 2026-12-19): names, types and docstrings say what a line "
            "means, and no comment silences a checker; `mb run --env krn python -m tests.helpers.comments --write src "
            f"tests examples docs` removes: {written}"
        )


def _comments() -> list[str]:
    """Where `src`, `tests`, `examples` and `docs` hold a comment that is neither a `TODO` nor a `FIXME`."""
    trees = ("src", "tests", "examples", "docs")
    files = (p for tree in trees for p in sources(ROOT / tree) if not _hidden(p))
    return [f"{p.relative_to(ROOT)}:{line}" for p in files for line in comments(p)]


def _objects(tree: ast.Module) -> list[int]:
    """The lines of a module that annotate with `object`."""
    notes = (getattr(node, name, None) for node in ast.walk(tree) for name in ("annotation", "returns"))
    names = (name for note in notes if isinstance(note, ast.expr) for name in ast.walk(note))
    return [name.lineno for name in names if isinstance(name, ast.Name) and name.id == "object"]


def _hidden(path: Path) -> bool:
    return any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT).parts)


@pytest.fixture
def device() -> host.Device:
    """The default device of the test: the usable GPU that launches run on."""
    return host.Device.current()


@pytest.fixture(autouse=True)
def no_debugger(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `breakpoint()` in a test kernel must never open pdb and wait for input during a test run."""
    monkeypatch.setenv("PYTHONBREAKPOINT", "0")


@pytest.fixture(autouse=True)
def no_shared_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The nv builds and programs held in process memory are shared by every key: each row starts with none."""
    monkeypatch.setattr(nv_backend, "_BUILDS", {})
    monkeypatch.setattr(nv_backend.backend, "_programs", {})


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """A test stopped by a form the compiler does not build yet is an expected failure until the form is built."""
    try:
        return (yield)
    except FormNotImplemented as waiting:
        pytest.xfail(f"waits for the IL: {waiting}")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--hardware", action="store_true", help="run tests that use devices on this host")
    parser.addoption("--require-hardware", action="store_true", help="fail if no selected device test passes")


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("require_hardware"):
        config.option.hardware = True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Every test of the integration suite runs on a device, which takes `--hardware`."""
    for item in items:
        if item.path.parent.name == "integration":
            item.add_marker("hardware")
        if "hardware" in item.keywords and not config.getoption("hardware"):
            item.add_marker(pytest.mark.skip(reason="pass --hardware to use this host's devices"))


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> None:
    """End the session at an error that leaves the CUDA context unusable. Every later test would fail with it."""
    if call.excinfo is not None and isinstance(error := call.excinfo.value, CUDAError) and error.sticky:
        pytest.exit(f"sticky CUDA error in {item.nodeid}: {str(error).partition('\n')[0]}", returncode=STICKY_EXIT)


def _gil_reenabled() -> bool:
    """Whether a free-threaded interpreter has its GIL on: one loaded module without free-threaded support does that."""
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED")) and sys._is_gil_enabled()


def pytest_collection_finish(session: pytest.Session) -> None:
    """Refuse a free-threaded run whose test modules, all imported now, turned the GIL on again (the krn-ft gate)."""
    if _gil_reenabled():
        raise pytest.UsageError(
            "the GIL is on in a free-threaded build after the test imports: a loaded module lacks free-threaded support"
        )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if (
        session.config.getoption("require_hardware")
        and isinstance(reporter, TerminalReporter)
        and not any("hardware" in report.keywords for report in reporter.stats.get("passed", []))
    ):
        reporter.write_line("No selected hardware test executed successfully.", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    if _gil_reenabled():
        if isinstance(reporter, TerminalReporter):
            reporter.write_line("The GIL was re-enabled during the session on a free-threaded build.", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_state, "_published", list(settings_state._published))
