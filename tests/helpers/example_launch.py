"""Run example subprocesses with the native-probe seam of the parent suite, and count the levels that ran.

After the example, `observed: capture=N device=N` says how many times each level executed: the example's own `capture`
and `emit` calls from `krn.debug`, and device launches through `Launcher.run`. The captures krn makes inside a launch
are not counted. `tests.helpers.notebook_run` prints this line for a notebook, and `main` prints it for a script.
"""

import os
import runpy
import sys
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from types import CodeType
from unittest.mock import patch

from krn import configure, debug
from krn.hw.devices import intel
from krn.runtime.launcher import Launcher

from . import mirror

TOOL = 3  # a sys.monitoring tool id no standard tool claims (0 debugger, 1 coverage, 2 profiler, 5 optimizer)


@contextmanager
def observing() -> Generator[Counter[str]]:
    """The counts of each level, kept while the block runs. Launches are counted by `sys.monitoring` as their function
    starts, so a failure raised through them carries no frame of this module and renders as it does in an application.
    The example's own captures are counted through the patched `krn.debug` names, so the captures krn makes inside a
    launch are not."""
    counts: Counter[str] = Counter()
    launch = Launcher.run.__code__

    def started(_code: CodeType, _offset: int) -> None:
        """A device launch: every backend runs its kernels on a device."""
        counts["device"] += 1

    def counted[**P, R](function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            counts["capture"] += 1
            return function(*args, **kwargs)

        return wrapper

    sys.monitoring.use_tool_id(TOOL, "krn-example-levels")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, started)
    sys.monitoring.set_local_events(TOOL, launch, sys.monitoring.events.PY_START)
    try:
        with patch.object(debug, "capture", counted(debug.capture)), patch.object(debug, "emit", counted(debug.emit)):
            yield counts
    finally:
        sys.monitoring.free_tool_id(TOOL)


def configured() -> None:
    """Configure krn for an example run: krn's own library, the backend the environment names, and no OpenVINO unless a
    hardware run asks for it."""
    options = {"lib.mode": "ours", "lib.tune": "off"}
    if backend := os.environ.get("KRN_BACKEND"):  # a configured backend runs every launch, counted where it runs it
        options["backend"] = backend
    configure(**options)
    if os.environ.get("KRN_HARDWARE") != "1":
        intel.openvino = None


def observed_line(counts: Counter[str]) -> str:
    """The `observed:` line that says how many times each level ran."""
    return f"observed: capture={counts['capture']} device={counts['device']}\n"


def main() -> None:
    configured()
    with observing() as counts:
        try:
            if os.environ.get("KRN_MIRROR"):
                mirror.main(counts)
            else:
                runpy.run_path(sys.argv[1], run_name="__main__")
        finally:
            sys.stdout.write(observed_line(counts))


if __name__ == "__main__":
    main()
