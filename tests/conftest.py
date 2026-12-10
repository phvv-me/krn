import ast
import importlib.util
import re
import sys
import sysconfig
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _pytest.terminal import TerminalReporter

from krn import configure, host, lib
from krn._internals.shortest import longs
from krn.backends import _cuda_python
from krn.errors import FormNotImplemented
from krn.hw.devices import intel
from krn.runtime import settings as settings_state
from krn.runtime.api import device_session

if TYPE_CHECKING:
    from krn.runtime.cuda_backend import CUDADevice

pytest_plugins = [
    "tests.helpers.marks",  # classifies tests by the devices they need and admits them against the machine
    "tests.helpers.compat.plugin",  # records the measured hardware runs when `--compat-out` is given
    "tests.helpers.lease",  # holds the card's lease across the CUDA tests of a hardware run
    "tests.helpers.sticky",  # ends a run at a sticky CUDA error, so `hardware_run` continues in a fresh process
    "tests.helpers.refusal_summary",  # prints the checked and not-run launch counts per device at the end
]

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
EXAMPLE_ROOT = ROOT / "examples" / "working"
KERNELS = TESTS / "kernels"
# the leaderboard (owner, 2026-11-27): one folder a problem, krn's versions beside the competitors' own code, timed by
# kbench through its own conftest; outside the default test paths, so a plain session never collects it
BENCH = TESTS / "bench"
SUITES = frozenset({"bench", "examples", "integration", "properties"})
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
CUDA_MODULES = (
    "cuda.",
    "krn._internals.cuda.core_",
    "krn._internals.cuda.status",
    "krn._internals.cuda.cuda_core_stack",
)


# the one file that holds C++: a line a function that only calls a vendor header's function (owner, 2026-11-19:
# "it is fine to write C++ if it is just calling a function like __nv_exp2")
HEADER_WRAPPERS = ROOT / "src" / "krn" / "_internals" / "cuda" / "header_link.py"


def pytest_sessionstart(session: pytest.Session) -> None:
    """Refuse the session when a test sits outside the four suites, a suite holds a fake, or C-family source is in the
    tree (owner rules of 2026-11-06 and 2026-11-07: no unit tests, no fakes, no C).

    The leaderboard holds other projects' code, so the fake scan reads the suites of krn's own tests alone."""
    stray = [p for p in TESTS.rglob("test_*.py") if p.relative_to(TESTS).parts[0] not in SUITES]
    stray += [p for p in TESTS.rglob("conftest.py") if p.parent not in (TESTS, BENCH)]
    fakes = [
        p
        for folder in sorted(SUITES - {"bench", "examples"})
        for p in sorted((TESTS / folder).rglob("*.py"))
        if FAKE.search(p.read_text())
    ]
    sources = [
        p
        for tree in ("src", "tests", "examples")
        for p in sorted((ROOT / tree).rglob("*"))
        if p.suffix in C_FAMILY and p.is_file() and not _hidden(p)
    ]
    strings = [
        f"{p.relative_to(ROOT)}: {node.value[:40]!r}"
        for p in sorted((ROOT / "src").rglob("*.py"))
        if not _hidden(p) and p != HEADER_WRAPPERS
        for node in ast.walk(ast.parse(p.read_text()))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and C_SOURCE.search(node.value)
    ]
    if offending := [*map(str, (*stray, *fakes, *sources)), *strings]:
        raise pytest.UsageError(
            "krn has no unit tests, fakes or C source (owner rules, 2026-11-06 and 2026-11-07): test files belong in "
            f"tests/examples, tests/integration, tests/properties or tests/bench. Offending: {offending}"
        )
    if long := _long_loops():
        raise pytest.UsageError(
            "a loop over every axis of a tensor is `items(x)`, not `items(x.shape[0], ...)` (owner, 2026-12-01); "
            f"`mb run --env krn python -m krn._internals.shortest --write src tests examples` rewrites: {long}"
        )


def _long_loops() -> list[str]:
    """Where `src`, `tests` and `examples` write `items(x.shape[0], ...)` over every axis of `x`."""
    files = (p for tree in ("src", "tests", "examples") for p in sorted((ROOT / tree).rglob("*.py")) if not _hidden(p))
    return [f"{found.path.relative_to(ROOT)}:{found.line}" for p in files for found in longs(p)]


def _hidden(path: Path) -> bool:
    return any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT).parts)


def _has_cuda_core() -> bool:
    return importlib.util.find_spec("cuda") is not None and importlib.util.find_spec("cuda.core") is not None


def _imports_cuda(path: Path) -> bool:
    """Whether a module-level import names `cuda`, or a krn module that imports `cuda.core`, as the module or a name."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        else:
            continue
        if any(name == "cuda" or name.startswith(CUDA_MODULES) for name in names):
            return True
    return False


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Without `cuda.core`, a test module that imports the cuda stack at module level is not collected; every other
    module runs, device-free, so the Mac still collects the suite."""
    if _has_cuda_core() or collection_path.suffix != ".py" or not collection_path.name.startswith("test_"):
        return None
    return _imports_cuda(collection_path)


@pytest.fixture
def device() -> host.Device:
    """The default device of the test: the usable GPU that launches run on."""
    return host.Device.current()


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch):
    """A fresh dispatcher for each mode: the environment is read once, when the first call builds it."""

    def use(mode: str) -> None:
        configure(**{"lib.mode": mode, "lib.tune": "off"})
        lib._dispatcher.cache_clear()

    published = list(settings_state._published)
    yield use
    monkeypatch.setattr(settings_state, "_published", published)
    lib._dispatcher.cache_clear()


@pytest.fixture(scope="session")
def gpu() -> CUDADevice:
    """The device of the CUDA backend for the first card. Skips without the cuda-python wheels or without a card."""
    backend = pytest.importorskip("krn.runtime.cuda_backend", reason="cuda-core and cuda-bindings are not installed")
    if (card := next((d for d in device_session().usable if isinstance(d, backend.CUDADevice)), None)) is None:
        pytest.skip("no CUDA card")
    return card


@pytest.fixture(autouse=True)
def no_debugger(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `breakpoint()` in a test kernel must never open pdb and wait for input during a test run."""
    monkeypatch.setenv("PYTHONBREAKPOINT", "0")


@pytest.fixture(autouse=True)
def no_shared_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cuda-python builds and programs held in process memory are shared by every key: each row starts with none."""
    monkeypatch.setattr(_cuda_python, "_BUILDS", {})
    monkeypatch.setattr(_cuda_python.cuda_python, "_programs", {})


@pytest.fixture(autouse=True)
def optional_native_probes(monkeypatch: pytest.MonkeyPatch, pytestconfig: pytest.Config) -> None:
    """OpenVINO's native plugin discovery aborts in the sandbox; opt into it with the other host probes."""
    if not pytestconfig.getoption("hardware"):
        monkeypatch.setattr(intel, "openvino", None)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """A test stopped by a form the compiler does not build yet is an expected failure until the form is built."""
    try:
        return (yield)
    except FormNotImplemented as waiting:
        pytest.xfail(f"waits for the IL: {waiting}")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--hardware", action="store_true", help="run tests that use devices on this host")
    parser.addoption("--krn-target", help="pin run.target for tests and their example scripts and notebooks")
    parser.addoption("--release", action="store_true", help="test installable release artifacts")
    parser.addoption("--release-index", metavar="VERSION", help="test an installed index release at this version")
    parser.addoption("--write-receipts", type=Path, metavar="DIR", help="save record/replay receipts in DIR")
    parser.addoption("--require-hardware", action="store_true", help="fail if no selected device test passes")
    # tests/integration/test_math_functions.py: which functions, types and targets a session checks
    parser.addoption("--math", help="math functions to check, comma-separated, or `all`; the common ones when unset")
    parser.addoption("--math-types", help="float types to check among f4, f6, f8, f16, bf16, f32; all when unset")
    parser.addoption("--math-devices", help="words of a vendor or an arch (apple, sm_120); every device when unset")


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("require_hardware"):
        config.option.hardware = True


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
def isolated_settings(monkeypatch: pytest.MonkeyPatch, pytestconfig: pytest.Config) -> None:
    monkeypatch.setattr(settings_state, "_published", list(settings_state._published))
    if target := pytestconfig.getoption("krn_target"):
        configure(target=target)
