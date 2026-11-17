"""Stop a hardware run at a sticky CUDA error, so one bad kernel fails one test and the rest run in a fresh process.

A sticky status leaves the process's CUDA context unusable, so every later test fails with the same error. The first
test that fails with one stays a failure, its line names it, and the session ends with `STICKY_EXIT` once the tests it
did not run are known. `--sticky-remaining` lists those tests and `--sticky-fault` records the fault for the driver in
`hardware_run`, which resumes from the list with `--sticky-only`.
"""

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

from krn._internals.driver import CUDAError

STICKY_EXIT = 70  # EX_SOFTWARE: the session stopped at a sticky CUDA error and its remaining tests run elsewhere


@dataclass(frozen=True, kw_only=True)
class Fault:
    """The first sticky error of a session: the test it failed in, the phase that raised it and its first message."""

    nodeid: str
    phase: str
    message: str

    def line(self) -> str:
        return f"{self.nodeid} ({self.phase}): {self.message}"


FAULT = pytest.StashKey[Fault]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("sticky", "stop a hardware run at a sticky CUDA error")
    group.addoption("--sticky-remaining", metavar="PATH", help="write the node ids not run after a sticky error")
    group.addoption("--sticky-fault", metavar="PATH", help="write the test and message of the sticky error")
    group.addoption("--sticky-only", metavar="PATH", help="run only the node ids listed in this file, in order")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if (path := config.getoption("sticky_only")) is None:
        return
    wanted = set(Path(path).read_text().splitlines())
    selected = [item for item in items if item.nodeid in wanted]
    if missing := wanted - {item.nodeid for item in selected}:
        raise pytest.UsageError(f"--sticky-only lists {len(missing)} test(s) not collected, e.g. {min(missing)}")
    items[:] = selected


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> None:
    """Keep the first sticky error of the session: where it was raised and its status line."""
    if call.excinfo is None or not isinstance(error := call.excinfo.value, CUDAError) or not error.sticky:
        return
    fault = Fault(nodeid=item.nodeid, phase=call.when, message=str(error).partition("\n")[0])
    item.session.stash.setdefault(FAULT, fault)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, bool | None, bool | None]:
    """Once the test that raised the sticky error has finished, record the tests after it and end the session."""
    outcome = yield
    if (fault := item.session.stash.get(FAULT, None)) is not None and fault.nodeid == item.nodeid:
        _stop(item, fault)
    return outcome


def _stop(item: pytest.Item, fault: Fault) -> None:
    session = item.session
    later = [after.nodeid for after in session.items[session.items.index(item) + 1 :]]
    if (path := session.config.getoption("sticky_remaining")) is not None:
        Path(path).write_text("".join(f"{nodeid}\n" for nodeid in later))
    if (path := session.config.getoption("sticky_fault")) is not None:
        Path(path).write_text(f"{fault.line()}\n")
    message = f"sticky CUDA error: {fault.line()}; {len(later)} test(s) did not run in this process"
    session.config.get_terminal_writer().line(message, red=True)
    if later:
        pytest.exit(message, returncode=STICKY_EXIT)
