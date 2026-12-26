"""
A helper may return from both arms of an `if`, and an entry kernel's returned value is refused

A helper that returns from both arms is rewritten to one trailing return, and gives the right values on the device,
with or without its return type: a literal returned from the earlier arm takes the type the other arm returns. A bare
`return` or `return None` at the end of an entry kernel is a no-op. A `return` that gives a value from an entry kernel
annotated `-> None` is refused at the expression: without that annotation the kernel returns the array. A type checker
refuses that kernel as well, so the example holds it as text (`krn.debug.from_text`).

Milestone: 1
Topics: return, helper functions, return types of helpers, refusals at the statement, entry kernels
Needs: 145_language_factor_kernels_into_helper_functions
"""

import inspect
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

import krn
from krn import debug, items, kernel
from krn import types as T
from krn.errors import CaptureError

REFUSED = debug.from_text(
    """
    from krn import items, kernel
    from krn import types as T


    @kernel
    def value_from_entry_kernel(x: T.vf32, out: T.vf32) -> None:
        for i in items(x):
            out[i] = x[i]
        return x + 2
    """,
    "refused_return_forms",
)

log = logging.getLogger("142_language_return_forms_in_kernels")


def _clamp_untyped_two_returns(v):
    if v > 1.0:
        return 1.0
    return v


def _clamp_typed_two_returns(v: T.f32) -> T.f32:
    if v > 1.0:
        return T.f32(1.0)
    return v


def clamp_one_return(v):
    result = v
    if v > 1.0:
        result = 1.0
    return result


@kernel
def clamp_with_untyped_two_returns(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = _clamp_untyped_two_returns(x[i])


@kernel
def clamp_with_typed_two_returns(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = _clamp_typed_two_returns(x[i])


@kernel
def clamp_with_one_return(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = clamp_one_return(x[i])


@kernel
def copy_then_bare_return(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i]
    return


@kernel
def copy_then_return_none(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i]
    return None


def refused_at_the_return(launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError at the line of the value `return` in `value_from_entry_kernel`."""
    this = Path(inspect.getfile(REFUSED))
    lines = this.read_text().splitlines()
    start = next(n for n, text in enumerate(lines, 1) if "def value_from_entry_kernel" in text)
    line = next(n for n in range(start, len(lines) + 1) if lines[n - 1].strip().startswith("return x"))
    try:
        launch()
    except CaptureError as error:
        assert f"{this.name}:{line}:" in str(error), str(error)
        log.info("refused at capture, line %d: %s", line, str(error).split(": error: ", 1)[1])
    else:
        raise AssertionError("expected CaptureError at the return")


def _check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = np.array([0.5, 2.0, 3.0, 0.25], np.float32)
        out = np.zeros(4, np.float32)
        clamp_with_untyped_two_returns(x, out)
        np.testing.assert_array_equal(out, np.array([0.5, 1.0, 1.0, 0.25], np.float32))
        log.info("%s an untyped helper with a literal in its first arm clamps to %s", level, out.tolist())

        clamp_with_typed_two_returns(x, out)
        np.testing.assert_array_equal(out, np.array([0.5, 1.0, 1.0, 0.25], np.float32))
        log.info("%s a helper typed -> T.f32 with two returns clamps to %s", level, out.tolist())

        clamp_with_one_return(x, out)
        np.testing.assert_array_equal(out, np.array([0.5, 1.0, 1.0, 0.25], np.float32))
        log.info("%s one trailing return clamps to %s", level, out.tolist())

        for name, kernel_fn in (("a bare return", copy_then_bare_return), ("return None", copy_then_return_none)):
            out[:] = 0
            kernel_fn(x, out)
            np.testing.assert_array_equal(out, x)
            log.info("%s %s at the end captures and writes the input through", level, name)

        out[:] = 0
        refused_at_the_return(lambda: REFUSED.value_from_entry_kernel(x, out))
        assert not out.any(), "the refused kernel wrote its output"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for found in krn.devices():
        _check(found)
