import argparse
import runpy
import sys
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from types import CodeType
from unittest.mock import patch

from krn import configure, debug
from krn.hw.devices import intel
from krn.runtime.launcher import Launcher

from . import mirror

TOOL = 3


@contextmanager
def observing() -> Generator[Counter[str]]:
    """The counts of each level, kept while the block runs. Launches are counted by `sys.monitoring` as their function
    starts, so a failure raised through them carries no frame of this module and renders as it does in an application.
    """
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


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--target")
    parser.add_argument("--backend")
    return parser.parse_args()


def configured(*, hardware: bool, backend: str | None, target: str | None) -> None:
    """Configure krn for an example run: krn's own library, the selected backend, and no OpenVINO unless a
    hardware run asks for it."""
    options = {"lib.mode": "ours", "lib.tune": "off"}
    if backend is not None:
        options["backend"] = backend
    if target is not None:
        options["target"] = target
    configure(**options)
    if not hardware:
        intel.openvino = None


def observed_line(counts: Counter[str]) -> str:
    """The `observed:` line that says how many times each level ran."""
    return f"observed: capture={counts['capture']} device={counts['device']}\n"


def main() -> None:
    args = arguments()
    configured(hardware=args.hardware, backend=args.backend, target=args.target)
    sys.argv = [str(args.path)]
    with observing() as counts:
        try:
            if args.mirror:
                mirror.main(counts, args.path)
            else:
                runpy.run_path(str(args.path), run_name="__main__")
        finally:
            sys.stdout.write(observed_line(counts))


if __name__ == "__main__":
    main()
