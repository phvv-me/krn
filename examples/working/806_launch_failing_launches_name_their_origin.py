"""Every delivered failure names the line that launched it, and two failing launches arrive as two members

A kernel launch records the line that made it, and a failure delivered at sync carries a note with that line, so the
host can tell which of several launches failed. A single failing launch arrives as its own exception with its launch
note. Two failing launches from two lines arrive together as an `ExceptionGroup` of two, one member per launch, and
each member names the line of its own launch.

Milestone: 1
Topics: launch origin, failure notes, several failing launches, synchronize
Needs: 160_language_recover_lanes_with_device_exceptions
"""

import logging
from pathlib import Path

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T

log = logging.getLogger("806_launch_failing_launches_name_their_origin")


@kernel
def fail_negative(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        if x[i] < 0.0:
            raise ValueError(f"negative input {x[i]:g}")
        out[i] = x[i]


def launch_line(marker: str) -> int:
    """The 1-based line of this file that holds `marker`, so a launch can be matched to its note."""
    return next(n for n, text in enumerate(Path(__file__).read_text().splitlines(), 1) if marker in text)


def names_line(note: str, line: int) -> bool:
    """True when a launch note names this file at `line`, as the notes print it."""
    return f"{Path(__file__).name}:{line} (" in note


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        x = krn.tensor(np.array([1, -2], np.float32), device=device)
        y = krn.tensor(np.array([3, -4], np.float32), device=device)

        try:
            fail_negative[device](x, krn.zeros(2, dtype=T.f32, device=device))  # lone launch
            device.sync()
        except ValueError as error:
            line = launch_line("# lone launch")
            assert str(error) == "negative input -2", str(error)
            assert any(names_line(note, line) for note in error.__notes__), error.__notes__
            log.info("%s a lone failure names its launch on line %d: %s", level, line, error.__notes__[-1])

        try:
            fail_negative[device](x, krn.zeros(2, dtype=T.f32, device=device))  # first launch
            fail_negative[device](y, krn.zeros(2, dtype=T.f32, device=device))  # second launch
            device.sync()
        except ExceptionGroup as group:
            first, second = launch_line("# first launch"), launch_line("# second launch")
            assert len(group.exceptions) == 2, group.exceptions
            for member, line in zip(sorted(group.exceptions, key=str), [first, second], strict=True):
                assert any(names_line(note, line) for note in member.__notes__), member.__notes__
            log.info("%s two failing launches: lines %d and %d, each member names its own", level, first, second)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
