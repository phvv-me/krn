"""Runs the programs of one file on one device, in a process of its own since a program may end it."""

import fcntl
import json
import signal
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import FrameType, TracebackType

import cyclopts
import numpy as np

import krn
from krn import T, debug
from krn.runtime.host import Device

from .meaning import disputes, expected
from .programs import Array, Computation, Size, computations
from .results import Row, cell, rows
from .rewrites import rewritten

APP = cyclopts.App(help=__doc__)
BATCH = 16e-3
FLIPS = 1e-4
HEAD = "from krn import *\nfrom krn import T\n\n\n@kernel"
LIMIT = 120
PATIENCE = 20
TURN = Path("/tmp/krn-contact.lock")


class _Attempt:
    """Runs a block for at most `LIMIT` seconds, the wait for its turn to be timed apart, and keeps the error that ended
    it."""

    error: BaseException | None = None

    @property
    def row(self) -> Row:
        """What became of a program that its error ended: `refused`, `crashed` or `slow`."""
        if isinstance(self.error, TimeoutError):
            return {"state": "slow", "note": f"over {LIMIT} s"}
        told = type(self.error).__module__.partition(".")[0] == "krn"
        said = str(self.error).partition("error: ")
        note = (said[2] or said[0]).partition("\n")[0]
        return {"state": "refused" if told else "crashed", "note": f"{type(self.error).__name__}: {note}"}

    def __enter__(self) -> _Attempt:
        signal.signal(signal.SIGALRM, _ring)
        signal.alarm(LIMIT)
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> bool:
        signal.alarm(0)
        self.error = error
        return isinstance(error, Exception)


def _asked(file: Path, *, rewrites: bool) -> Iterator[tuple[Computation, str, str, str, Size]]:
    """Each program of a file at each size, or each rewrite of it at the first one.

    That is its computation, its name, its text, a name for its function and the size."""
    for number, computation in enumerate(computations(file)):
        programs, sizes = computation.programs.items(), computation.sizes
        if rewrites:
            again = {f"{name}, {how}": text for name, body in programs for how, text in rewritten(body).items()}
            programs, sizes = [each for each in again.items() if disputes(computation, each[1]) is None], sizes[:1]
        for style, (name, body) in enumerate(programs):
            for step, size in enumerate(sizes):
                yield computation, name, body, f"{file.stem}_{number}_{style}_{step}", size


def _error(found: Array, answer: Array, within: float) -> str:
    """How far a result is from the reference, nothing up to rounding.

    A flag or a place that hangs on rounding may flip once in a while over a long array."""
    if found.dtype.kind in "iu" and np.mean(found != answer) < FLIPS:
        return ""
    if np.allclose(found, answer, rtol=1e-3, atol=within * float(np.abs(answer).max(initial=0)), equal_nan=True):
        return ""
    return f"off by {np.nanmax(np.abs(found - answer)):.3g} where values reach {np.abs(answer).max():.3g}"


def _microseconds(device: Device, launch: Callable[[], None]) -> float:
    """The time of a launch behind others like it, the best of four batches that each outlast `BATCH`."""

    def batch(count: int) -> float:
        start = time.perf_counter()
        for _ in range(count):
            launch()
        device.sync()
        return time.perf_counter() - start

    count = 1
    while batch(count) < BATCH:
        count *= 2
    return min(batch(count) for _ in range(4)) / count * 1e6


def _ran(device: Device, computation: Computation, body: str, called: str, size: Size) -> Row:
    """What became of a program at one size: `right` with its time, `wrong`, or what ended it.

    Its answer is checked there twice and at a small size, where one lost element cannot hide."""
    start = time.perf_counter()

    def launched(size: Size) -> tuple[str, Callable[[], None]]:
        """What is wrong with the result of a launch, and the launch."""
        operands = computation.inputs(size)
        given = [krn.tensor(each, device=device) if isinstance(each, np.ndarray) else each for each in operands]
        answer = expected(computation, body, size)
        out = krn.zeros(answer.shape, dtype=getattr(T, computation.result), device=device)
        program(*given, out)
        far = _error(out.numpy(), answer, computation.within)
        return f"{far}, for {dict(size)}" if far else "", partial(program, *given, out)

    with _Attempt() as attempt:
        program = getattr(debug.from_text(computation.source(body, called, HEAD), called), called)
        far, launch = launched(size)
        if (first := round(time.perf_counter() - start, 3)) > PATIENCE:
            return {"state": "slow", "note": f"its first call took {first} s", "first": first}
        if far := far or launched(size)[0] or launched(computation.small()[0])[0]:
            return {"state": "wrong", "note": far}
        with TURN.open("w") as turn:
            signal.alarm(0)
            fcntl.flock(turn, fcntl.LOCK_EX)
            signal.alarm(LIMIT)
            return {"state": "right", "us": _microseconds(device, launch), "first": first}
    return attempt.row


def _ring(_signal: int, _frame: FrameType | None) -> None:
    raise TimeoutError


@APP.default
def run(file: Path, arch: str, results: Path, *, rewrites: bool = False) -> None:
    """Run the programs of a file on the device `arch` that `results` has no line for yet.

    Each leaves a line, which stands there before it runs, so that one which ends the process is known by it."""
    device = next(each for each in krn.devices() if each.target.arch == arch)
    known = {cell(row) for row in rows(results)}
    for computation, name, body, called, size in _asked(file, rewrites=rewrites):
        about: Row = {"arch": arch, "title": computation.title, "size": json.dumps(size), "program": name}
        if cell(about) in known:
            continue
        about["listed"] = name.partition(",")[0] in computation.refused
        with results.open("a") as log:
            log.write(json.dumps({**about, "state": "crashed", "note": "it ended its process"}) + "\n")
        row = _ran(device, computation, body, called, size)
        with results.open("a") as log:
            log.write(json.dumps({**about, "note": "", **row}) + "\n")
        if row["state"] == "crashed":
            raise SystemExit("a fault may have broken the device for this process, so another goes on")


if __name__ == "__main__":
    APP()
