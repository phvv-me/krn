"""Device `print` on every device `krn.devices()` lists: the lines of all lanes reach file descriptor 1 at the next
sync, and their multiset is the multiset Python formats from the same values. The order of lanes is unspecified, so
the lines are compared sorted. On Apple, a launch whose lines overflow the device's log buffer reports the lines it
lost, and the emitted and delivered counts add up to the lanes that printed; NVIDIA's printf FIFO still loses lines
without a count. The CPU backend has no print sink yet, so on the CPU device the case asserts that refusal by name.
"""

import contextlib
import logging
import os
import re
import tempfile
from collections.abc import Generator
from typing import IO

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import CPU

LANES = 300
OVERFLOW_LANES = 100_000


@kernel
def report(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        print("lane", i, "value", x[i], n[i], x[i] > 0.0)
        out[i] = x[i]


@contextlib.contextmanager
def file_descriptor_one() -> Generator[IO[str]]:
    """Redirect file descriptor 1 into a temporary file, below Python's sys.stdout, where the device's lines go."""
    saved = os.dup(1)
    with tempfile.TemporaryFile("w+") as sink:
        os.dup2(sink.fileno(), 1)
        try:
            yield sink
        finally:
            os.dup2(saved, 1)
            os.close(saved)


def expected_line(lane: int, value: np.float32, count: int) -> str:
    """The line the kernel prints for `lane`, formatted as Python formats the values of C's `%g`, `%d` and `%s`."""
    return f"lane {lane} value {float(value):g} {count} {'True' if value > 0.0 else 'False'}"


def test_every_lane_prints_its_line_once_on_every_device() -> None:
    x = np.linspace(-2.0, 2.0, LANES, dtype=np.float32)
    n = np.arange(LANES, dtype=np.int32) - 150
    for device in krn.devices():
        out = krn.zeros(LANES, dtype=T.f32, device=device)
        if isinstance(device.target, CPU):
            with pytest.raises(TargetError, match="the CPU backend has no print sink yet"):
                report(krn.tensor(x, device=device), krn.tensor(n, device=device), out, launch=Items(LANES))
            continue
        with file_descriptor_one() as printed:
            report(krn.tensor(x, device=device), krn.tensor(n, device=device), out, launch=Items(LANES))
            device.sync()
            printed.seek(0)
            lines = sorted(printed.read().splitlines())
        expected = sorted(expected_line(lane, x[lane], int(n[lane])) for lane in range(LANES))
        assert lines == expected, device.target.arch
        np.testing.assert_array_equal(out.numpy(), x)


def test_an_overflowing_launch_reports_the_lines_its_log_buffer_lost(caplog: pytest.LogCaptureFixture) -> None:
    x = np.linspace(-2.0, 2.0, OVERFLOW_LANES, dtype=np.float32)
    n = np.arange(OVERFLOW_LANES, dtype=np.int32)
    for device in krn.devices():
        if device.target.vendor != "apple":
            continue
        out = krn.zeros(OVERFLOW_LANES, dtype=T.f32, device=device)
        caplog.clear()
        with file_descriptor_one() as printed, caplog.at_level(logging.WARNING, logger="krn"):
            report(krn.tensor(x, device=device), krn.tensor(n, device=device), out, launch=Items(OVERFLOW_LANES))
            device.sync()
            printed.seek(0)
            delivered = len(printed.read().splitlines())
        (warning,) = [record.getMessage() for record in caplog.records if "were lost" in record.getMessage()]
        report_match = re.search(r"(\d+) print lines .* were lost: .*, so (\d+) of the (\d+) lines", warning)
        assert report_match is not None, warning
        lost, kept, emitted = (int(group) for group in report_match.groups())
        assert emitted == OVERFLOW_LANES and kept == delivered
        assert lost == emitted - delivered > 0
