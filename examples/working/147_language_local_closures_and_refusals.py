"""
A local `def` or `lambda` closes over the enclosing runtime value at each call, and the forms that would need state
refuse

A lambda given to `map` reads a runtime local computed from the array, so the closure sees the value the kernel holds
when it runs. A local helper reads the enclosing binding where it is called, so the same helper gives a different
result after the binding is rebound, which Python's late binding predicts. Three forms need state the capture does
not keep and are refused by name: `nonlocal` (return the new value and assign it), recursion (a helper is expanded at
each call, so it would never end), and a helper that calls itself through its own name.

Milestone: 1
Topics: closures, lambdas, late binding, nonlocal, recursion refusals
Needs: 145_language_factor_kernels_into_helper_functions
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("147_language_local_closures_and_refusals")


@kernel
def scale_by_runtime_local(x) -> T.vf32:
    scale = x[0] + 1.0
    return x.map(lambda v: v * scale)


@kernel
def add_the_enclosing_shift(x, first, second) -> None:
    shift = x[0]

    def add(v):
        return v + shift

    for i in items(x):
        first[i] = add(x[i])
    shift = x[1]
    for i in items(x):
        second[i] = add(x[i])


@kernel
def rebind_with_nonlocal(x, out) -> None:
    total = 0.0

    def accumulate(v):
        nonlocal total
        total = total + v
        return total

    for i in items(x):
        out[i] = accumulate(x[i])


@kernel
def helper_calls_itself(x, out) -> None:
    def countdown(n):
        return countdown(n - 1)

    for i in items(x):
        out[i] = countdown(x[i])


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
        x = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
        mapped = scale_by_runtime_local(x).numpy()
        np.testing.assert_array_equal(mapped, x * np.float32(2.0))
        log.info("%s a lambda closed over a runtime local maps to %s", level, mapped.tolist())

        first = np.zeros(4, np.float32)
        second = np.zeros(4, np.float32)
        add_the_enclosing_shift(x, first, second)
        np.testing.assert_array_equal(first, x + x[0])
        np.testing.assert_array_equal(second, x + x[1])
        log.info(
            "%s the same helper reads the binding at each call: %s then %s", level, first.tolist(), second.tolist()
        )

        out = np.zeros(4, np.float32)
        refused(
            level,
            "nonlocal",
            "`nonlocal` is not supported: return the new value and assign it",
            lambda: rebind_with_nonlocal(x, out),
        )
        refused(
            level,
            "a helper that calls itself",
            "recursion is not supported",
            lambda: helper_calls_itself(x, out),
        )
        assert not out.any(), "a refused kernel wrote its output"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
