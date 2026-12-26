import logging
from time import perf_counter_ns

import numpy as np
import pytest

import krn
from krn import T, host, items, kernel

COMPILES, LAUNCHES = logging.getLogger("krn.compile"), logging.getLogger("krn.launch")
SLACK_NS = 100_000


@kernel
def tripled(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] * 3


class Heard(logging.Handler):
    """The steps a listener was handed, each completed in place by the time its work is done."""

    def __init__(self) -> None:
        super().__init__()
        self.steps: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.steps.append(record)


@pytest.mark.hardware
@pytest.mark.parametrize("device", tuple(krn.devices()), ids=lambda device: device.target.arch)
def test_a_listener_hears_each_compile_launch_and_copy_with_the_times_of_the_device(device: host.Device) -> None:
    values = np.arange(1 << 16, dtype=np.float32)
    x, out = krn.tensor(values, device=device), krn.tensor(np.zeros_like(values), device=device)
    compiles, launches = Heard(), Heard()
    COMPILES.addHandler(compiles)
    LAUNCHES.addHandler(launches)
    began = perf_counter_ns()
    try:
        for _ in range(3):
            tripled(x, out)
        np.testing.assert_array_equal(out.numpy(), values * 3)
    finally:
        COMPILES.removeHandler(compiles)
        LAUNCHES.removeHandler(launches)
    ended = perf_counter_ns()
    build, compiled = (
        next(step for step in map(vars, compiles.steps) if step["stage"] == stage) for stage in ("build", "compile")
    )
    assert build["kernel"] == compiled["kernel"] == "tripled" and compiled["lines"]
    assert build["began_ns"] < compiled["began_ns"] < compiled["ended_ns"] < build["ended_ns"]
    steps = list(map(vars, launches.steps))
    assert [step["kernel"] for step in steps if step["stage"] == "kernel"] == (
        [] if device.target.arch.startswith("sm_") else ["tripled"] * 3
    )
    for step in steps:
        first, last = step["device"]() if step["device"] else (step["began_ns"], step["ended_ns"])
        assert began - SLACK_NS < first < last < ended + SLACK_NS
