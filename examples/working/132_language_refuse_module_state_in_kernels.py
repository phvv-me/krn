"""
A kernel reads a module constant written as a number literal, and cannot change module state or call the standard
library

A kernel is captured from its source, so a module-level name has a value at capture only when it is bound once to a
number literal: `SCALE = 3.0` is read as that value, and `x[i] * SCALE` is a float32 multiply. The list `COUNT` is
module state, and a kernel that writes `COUNT[0]` is refused with the rule and the two spellings that work: an argument,
or a `Const` field. `random.random()` is refused because the standard library is not a kernel's vocabulary, so the
random draw must come from a counter-based generator. Each refusal names the name at the statement that uses it, and
the output array stays untouched, since capture runs before any device write.

Milestone: 1
Topics: capture effects, module constants and module state, the standard library, refusals
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging
import random
from collections.abc import Callable

import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("132_language_refuse_module_state_in_kernels")
SCALE = 3.0
COUNT = [0]


@kernel
def read_module_scale(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * SCALE


@kernel
def write_module_count(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        COUNT[0] += 1
        out[i] = x[i]


@kernel
def draw_standard_library(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * random.random()


@kernel
def scale_by_argument(x: T.vf32, scale: T.f32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * scale


def refused(level: str, name: str, fragment: str, launch: Callable[[], None], out: np.ndarray) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`, and `out` must stay zero."""
    try:
        launch()
    except CaptureError as error:
        assert fragment in str(error), str(error)
        assert not out.any(), f"{name} wrote its output"
        log.info("%s %s refused at capture: %s", level, name, fragment)
    else:
        raise AssertionError(f"expected CaptureError for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    x = np.arange(4, dtype=np.float32)
    scaled = np.zeros(4, np.float32)
    read_module_scale[device](x, scaled)
    np.testing.assert_array_equal(scaled, x * np.float32(SCALE))
    log.info("%s a module constant is read as its value: %s", level, scaled.tolist())
    out = np.zeros(4, np.float32)
    refused(
        level,
        "a module variable mutated",
        "module variable `COUNT` is not visible in a kernel",
        lambda: write_module_count[device](x, out),
        out,
    )
    refused(
        level,
        "a standard library call",
        "the standard library is not available in a kernel",
        lambda: draw_standard_library[device](x, out),
        out,
    )
    by_argument = np.zeros(4, np.float32)
    scale_by_argument[device](x, np.float32(SCALE), by_argument)
    np.testing.assert_array_equal(by_argument, x * np.float32(SCALE))
    log.info("%s the same scale passed as an argument: %s", level, by_argument.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
