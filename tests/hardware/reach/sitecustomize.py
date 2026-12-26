"""Record each line of krn that a process runs, as `path:number` in a file of its own under `KRN_REACHED`.

Python imports this module by itself where its folder is on `PYTHONPATH`. A crash loses no line, since
each is written at once."""

import os
import sys
from pathlib import Path
from types import CodeType

PACKAGE = "/src/krn/"


def record(folder: Path) -> None:
    """Write each line of krn once, when it first runs."""
    folder.mkdir(parents=True, exist_ok=True)
    out = os.open(folder / f"{os.getpid()}.txt", os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    monitor = sys.monitoring

    def ran(code: CodeType, number: int) -> int:
        _, found, path = code.co_filename.rpartition(PACKAGE)
        if found:
            os.write(out, f"{path}:{number}\n".encode())
        return monitor.DISABLE

    monitor.use_tool_id(monitor.COVERAGE_ID, "krn-reach")
    monitor.register_callback(monitor.COVERAGE_ID, monitor.events.LINE, ran)
    monitor.set_events(monitor.COVERAGE_ID, monitor.events.LINE)


if asked := os.environ.get("KRN_REACHED"):
    record(Path(asked))
