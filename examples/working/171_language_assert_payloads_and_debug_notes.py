"""A kernel `assert` and a `raise` with device values are delivered to the host with the notes that locate them

An `assert` in a kernel is an `AssertionError` on every device, and its message is the text written in the assert. A
`raise` whose message is an f-string reads its values from device memory when the lane fails, so the host sees the row
and the value that failed. Each delivered exception carries notes: the kernel and the file, line and column of the raise
or the assert, and the item and the block and thread that failed. The lanes that did not fail keep their writes.

Milestone: 1
Topics: assert in kernels, payloads read from device memory, source notes, item and thread notes
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging
from functools import partial
from pathlib import Path

import numpy as np

import krn
from krn import host, items, kernel
from krn import types as T

log = logging.getLogger("171_language_assert_payloads_and_debug_notes")


@kernel
def checked_assert(x, out) -> None:
    for i in items(out):
        assert x[i] != 0.0, "x must not be zero"
        out[i] = 1.0 / x[i]


@kernel
def negative_rows(x, out) -> None:
    for i in items(out):
        if x[i] < 0.0:
            raise ValueError(f"row {i} value {x[i]:g}")
        out[i] = x[i]


def line_of(marker: str) -> int:
    """The 1-based line of this file that holds `marker`."""
    return next(n for n, text in enumerate(Path(__file__).read_text().splitlines(), 1) if marker in text)


def delivered(device: host.Device, error_class: type[BaseException], launch: partial) -> BaseException:
    """Runs one launch that must deliver `error_class` at sync, and returns that exception."""
    try:
        launch()
        device.sync()
    except error_class as error:
        return error
    raise AssertionError(f"no {error_class.__name__} was delivered")


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            name = Path(__file__).name

            x = krn.tensor(np.array([2, 0, 4], np.float32))  # lane 1 fails the assert
            out = krn.zeros(3, dtype=T.f32)
            error = delivered(device, AssertionError, partial(checked_assert, x, out))
            assert str(error) == "x must not be zero", str(error)
            line = line_of("assert x[i] != 0.0")
            assert any("checked_assert at " in note and f"{name}:{line}:" in note for note in error.__notes__), (
                error.__notes__
            )
            assert "item 1 (block 0, thread 1)" in error.__notes__, error.__notes__
            np.testing.assert_array_equal(out.numpy(), np.array([0.5, 0.0, 0.25], np.float32))
            log.info(
                "%s assert delivered as AssertionError(%r) with its line and item; lanes 0 and 2 kept their writes",
                level,
                str(error),
            )

            x = krn.tensor(np.array([1, -2, 3], np.float32))  # lane 1 raises with the value it read
            out = krn.zeros(3, dtype=T.f32)
            error = delivered(device, ValueError, partial(negative_rows, x, out))
            assert str(error) == "row 1 value -2", str(error)
            line = line_of('raise ValueError(f"row')
            assert any("negative_rows at " in note and f"{name}:{line}:" in note for note in error.__notes__), (
                error.__notes__
            )
            assert "item 1 (block 0, thread 1)" in error.__notes__, error.__notes__
            np.testing.assert_array_equal(out.numpy(), np.array([1, 0, 3], np.float32))
            log.info("%s payload read from device memory: %s; notes %s", level, str(error), error.__notes__)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
