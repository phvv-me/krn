import contextlib
import os
import tempfile
from collections.abc import Generator
from typing import IO

import numpy as np

import krn
from krn import Items, debug
from krn import types as T

LANES = 300
SINKS = ("nv", "apple")


PRINTING = debug.from_text(
    """
    from krn import Vector, items, kernel
    from krn import types as T


    @kernel
    def report(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
        for i in items(x):
            print("lane", i, "value", x[i], n[i], x[i] > 0.0)
            out[i] = x[i]
    """,
    "printing_device_print",
)
report = PRINTING.report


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
        if device.target.vendor not in SINKS:
            continue
        with file_descriptor_one() as printed:
            report(krn.tensor(x, device=device), krn.tensor(n, device=device), out, launch=Items(LANES))
            device.sync()
            printed.seek(0)
            lines = sorted(printed.read().splitlines())
        expected = sorted(expected_line(lane, x[lane], int(n[lane])) for lane in range(LANES))
        assert lines == expected, device.target.arch
        np.testing.assert_array_equal(out.numpy(), x)
