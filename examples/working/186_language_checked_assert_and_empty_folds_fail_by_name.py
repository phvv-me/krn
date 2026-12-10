"""A kernel `assert` on a lane and a `max` over an empty range fail by name, with the notes that place them

An `assert` that fails in a lane is an `AssertionError` with the constant text the assert was written with, and its
notes name the kernel, the file, line and column of the assert, the item and the block and thread of the lane, and the
line of the launch. A `max` over a range that runs zero times is a `ValueError` on every device, named after the fold. A
launch that fails in two lanes with the same message delivers one member, and its note counts the other lane. The lanes
that did not fail keep their writes.

Milestone: 1
Topics: assert in kernels, empty folds, notes that name the launch, the first note, identical failures
Needs: 171_language_assert_payloads_and_debug_notes
"""

import logging
from pathlib import Path

import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.errors import KernelErrorGroup

log = logging.getLogger("186_language_checked_assert_and_empty_folds_fail_by_name")


@kernel
def checked_inverse(x, out) -> None:
    for i in items(out):
        assert x[i] != 0.0, "x must not be zero"
        out[i] = 1.0 / x[i]


@kernel
def largest(x, n: T.u32, out) -> None:
    for i in items(out):
        out[i] = max(x[j] for j in range(n))


def line_of(marker: str) -> int:
    """The 1-based line of this file that holds `marker`."""
    return next(n for n, text in enumerate(Path(__file__).read_text().splitlines(), 1) if marker in text)


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        path = str(Path(__file__))
        level = f"[device {device.target.arch}]"

        x = krn.tensor(np.array([2, 0, 0, 4], np.float32))  # lanes 1 and 2 fail the same assert
        out = krn.zeros(4, dtype=T.f32)
        try:
            checked_inverse(x, out)  # the failing launch
            device.sync()
        except KernelErrorGroup as failure:
            (error,) = failure.exceptions
            group_notes = failure.__notes__
        else:
            raise AssertionError("the assert did not fail")
        notes = error.__notes__
        assert str(error) == "x must not be zero", str(error)
        line = line_of("assert x[i] != 0.0")
        assert notes[0].startswith(f"raised in kernel checked_inverse at {path}:{line}:"), notes
        assert notes[1] == "item 1 (block 0, thread 1)", notes
        assert notes[2] == "1 other lane failed identically", notes
        launch = line_of("# the failing launch")
        assert any(f"launched at {path}:{launch} " in note for note in group_notes), group_notes
        np.testing.assert_array_equal(out.numpy(), np.array([0.5, 0.0, 0.0, 0.25], np.float32))
        log.info("%s assert: notes %s; lanes 0 and 3 kept their writes", level, notes)

        x = krn.tensor(np.array([1, 2, 3], np.float32))
        try:
            largest(x, np.uint32(0), krn.zeros(3, dtype=T.f32))
            device.sync()
        except KernelErrorGroup as failure:
            (error,) = failure.exceptions
            assert isinstance(error, ValueError) and str(error) == "max() iterable argument is empty", str(error)
            log.info("%s max over an empty range fails by name: %s", level, str(error))
        else:
            raise AssertionError("max over an empty range was honored")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
