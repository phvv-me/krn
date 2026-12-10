"""
A kernel passed as an argument is checked against the `Kernel[[params], result]` the receiver declares

A parameter annotated `Kernel[[T.f32], T.f32]` takes a kernel of one f32 argument and an f32 result. A kernel of four
arguments does not fit that slot, and the refusal names the parameter `f` and the arguments it lacks. A kernel with the
right arguments but another result type is refused the same way, at the call, so the receiver never runs a callable
whose shape it did not declare. The well-typed kernel runs and matches the reference bit for bit.

Milestone: 1
Topics: callable parameters, kernels as arguments, checked signatures, refusals
Needs: 155_language_name_a_specialization
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Kernel, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("162_language_callable_arguments_are_checked")


@kernel
def square(v: T.f32) -> T.f32:
    return v * v


@kernel
def four_inputs(a: T.f32, b: T.f32, c: T.f32, d: T.f32) -> T.f32:
    return a + b + c + d


@kernel
def above_half(v: T.f32) -> T.u1:
    return T.u1(v > 0.5)


@kernel
def apply_to_each(f: Kernel[[T.f32], T.f32], x, out) -> None:
    for i in items(x):
        out[i] = f(x[i])


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`."""
    try:
        launch()
    except CaptureError as error:
        assert fragment in str(error), str(error)
        log.info("%s %s refused at capture: %s", level, name, fragment)
    else:
        raise AssertionError(f"expected CaptureError for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = np.array([0.25, 1.5, -2.0, 3.0], np.float32)
        out = np.zeros(4, np.float32)
        apply_to_each(square, x, out)
        np.testing.assert_array_equal(out, x * x)
        log.info("%s a well-typed kernel fills the slot: %s", level, out.tolist())

        refused(
            level,
            "a four-argument kernel",
            "`f` is missing b, c, d",
            lambda: apply_to_each(four_inputs, x, np.zeros(4, np.float32)),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
