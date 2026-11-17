"""
`return` ends a kernel or a helper once, at its last statement, and every other `return` is refused where it stands

A helper that returns from two branches is refused at the second `return`, since capture would otherwise keep one branch
and drop the other; the same helper written with one trailing `return` gives the right values on the device. A bare
`return` or `return None` at the end of an entry kernel is a no-op. A `return` that gives a value from an entry kernel
annotated `-> None` is refused at the expression, because a kernel writes its result to an argument. Returned arrays
are planned in #return-contract, so this example refuses rather than guesses.

Milestone: 1
Topics: return, helper functions, refusals at the statement, entry kernels
Needs: 145_language_factor_kernels_into_helper_functions
"""

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("142_language_return_forms_in_kernels")
THIS = Path(__file__).resolve()


def clamp_two_returns(v):
    if v > 1.0:
        return 1.0
    else:
        return v


def clamp_one_return(v):
    result = v
    if v > 1.0:
        result = 1.0
    return result


@kernel
def clamp_with_two_returns(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = clamp_two_returns(x[i])


@kernel
def clamp_with_one_return(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = clamp_one_return(x[i])


@kernel
def copy_then_bare_return(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]
    return


@kernel
def copy_then_return_none(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]
    return None


@kernel
def value_from_entry_kernel(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]
    return x + 2


def refusal_line(launch: Callable[[], None], line: int) -> None:
    """The launch must raise a CaptureError that points at the source `line` of the refused `return`."""
    try:
        launch()
    except CaptureError as error:
        assert f"{THIS.name}:{line}:" in str(error), str(error)
        log.info("refused at capture, line %d: %s", line, str(error).split(": error: ", 1)[1])
    else:
        raise AssertionError("expected CaptureError at the return")


def return_line() -> int:
    """The 1-based line of the value `return` in `value_from_entry_kernel`."""
    lines = THIS.read_text().splitlines()
    start = next(n for n, text in enumerate(lines, 1) if "def value_from_entry_kernel" in text)
    return next(n for n in range(start, len(lines) + 1) if lines[n - 1].strip().startswith("return x"))


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    x = np.array([0.5, 2.0, 3.0, 0.25], np.float32)
    out = np.zeros(4, np.float32)
    try:
        clamp_with_two_returns[device](x, out)
    except CaptureError as error:
        assert "`return` must be the last statement" in str(error), str(error)
        assert not out.any(), "the refused helper wrote its output"
        log.info("%s a second return in a helper is refused at capture", level)
    else:
        raise AssertionError("expected CaptureError for two returns in a helper")

    clamp_with_one_return[device](x, out)
    np.testing.assert_array_equal(out, np.array([0.5, 1.0, 1.0, 0.25], np.float32))
    log.info("%s one trailing return clamps to %s", level, out.tolist())

    for name, kernel_fn in (("a bare return", copy_then_bare_return), ("return None", copy_then_return_none)):
        out[:] = 0
        kernel_fn[device](x, out)
        np.testing.assert_array_equal(out, x)
        log.info("%s %s at the end captures and writes the input through", level, name)

    out[:] = 0
    refusal_line(lambda: value_from_entry_kernel[device](x, out), return_line())
    assert not out.any(), "the refused kernel wrote its output"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
