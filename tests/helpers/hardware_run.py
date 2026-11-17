"""Run a hardware selection in fresh processes, so a sticky CUDA error costs one test and the tests after it run next.

`python -m tests.helpers.hardware_run OUT -- PYTEST_ARGS...` runs pytest over the selection in segments. A segment
that stops at a sticky error (`sticky.STICKY_EXIT`) has named its fault, and the next segment runs exactly the tests it
did not reach, until none remain. Segment N writes `OUT/segment-NN.xml`, its receipts under `OUT/segment-NN/`, and its
fault and remaining ids beside them; `OUT/faults.txt` lists every fault. The driver exits 1 when a test failed or a
fault was seen, and with the code of any segment that ended otherwise. It holds no card lease: each segment takes and
releases its own at its test loop, so the next one can take it.
"""

import logging
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from tests.helpers.sticky import STICKY_EXIT

LOG = logging.getLogger(__name__)
type Runner = Callable[[list[str]], int]


def _pytest(arguments: list[str]) -> int:
    return subprocess.run([sys.executable, "-m", "pytest", *arguments], check=False).returncode


class Driver:
    """The segments of one selection: each runs the tests the previous segment did not reach."""

    def __init__(self, out: Path, pytest_args: Sequence[str], runner: Runner = _pytest) -> None:
        self.out, self.pytest_args, self.runner = out, list(pytest_args), runner
        self.codes: list[int] = []
        self.faults: list[str] = []

    def run(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        only: Path | None = None
        number = 1
        while True:
            code = self.runner(self.arguments(number, only))
            self.codes.append(code)
            LOG.info("segment %d exit %d", number, code)
            fault = self.fault(number)
            if fault is not None:
                self.faults.append(fault)
                LOG.error("segment %d hit a sticky CUDA error: %s", number, fault)
            if code != STICKY_EXIT:
                break
            if fault is None:
                raise RuntimeError(f"segment {number} stopped at a sticky CUDA error but wrote no fault record")
            if not (only := self.remaining(number)).read_text().strip():
                break
            number += 1
        (self.out / "faults.txt").write_text("".join(f"{fault}\n" for fault in self.faults))
        LOG.info("%d segment(s), %d sticky fault(s); the faults are in %s", len(self.codes), len(self.faults), self.out)
        return self.verdict()

    def arguments(self, number: int, only: Path | None) -> list[str]:
        arguments = [
            *self.pytest_args,
            f"--junitxml={self.out / f'segment-{number:02d}.xml'}",
            f"--compat-out={self.out / f'segment-{number:02d}'}",
            f"--sticky-remaining={self.remaining(number)}",
            f"--sticky-fault={self.fault_path(number)}",
        ]
        return arguments if only is None else [*arguments, f"--sticky-only={only}"]

    def remaining(self, number: int) -> Path:
        return self.out / f"segment-{number:02d}.remaining.txt"

    def fault_path(self, number: int) -> Path:
        return self.out / f"segment-{number:02d}.fault.txt"

    def fault(self, number: int) -> str | None:
        path = self.fault_path(number)
        return path.read_text().strip() if path.exists() else None

    def verdict(self) -> int:
        if unexpected := [code for code in self.codes if code not in (0, 1, STICKY_EXIT)]:
            return unexpected[0]
        return 1 if self.faults or 1 in self.codes else 0


def main(argv: Sequence[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out, separator, *pytest_args = argv
    if separator != "--":
        raise SystemExit("usage: python -m tests.helpers.hardware_run OUT -- PYTEST_ARGS...")
    return Driver(Path(out), pytest_args).run()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
