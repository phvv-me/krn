"""
Signed `//` and `%` fold at capture with Python's floor semantics, and a constant that fails is refused as the Python
error it is

`-7 // 3` is -3 and `-7 % 3` is 2, the Python results, so a kernel that writes them gets those constants, and `x // y`
on two i32 parameters captures and runs. A constant division by zero is refused at capture with a
ConstantZeroDivisionError, which is both a CaptureError and a ZeroDivisionError, so a caller catching either one catches
it. A literal that does not fit its dtype is a ConstantOverflowError, also both a CaptureError and an OverflowError: `x
+ 300` with x a u8 is refused by name. Arithmetic on typed constants such as `T.u8(200) + 100` is not folded here and is
checked at run time by the lowering of #num-divzero-lowering, which this example does not show.

Milestone: 2
Topics: floor division, modulo, constant folding, capture errors that are Python errors
Needs: 200_numerics_count_bits_and_use_scalar_math
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Items, items, kernel
from krn.errors import CaptureError

log = logging.getLogger("272_numerics_fold_signed_floor_division_at_capture")


@kernel
def python_floor_constants(out) -> None:
    out[0] = -7 // 3
    out[1] = -7 % 3


@kernel
def floor_divide_parameters(x, y, out) -> None:
    for i in items(x):
        out[i] = x[i] // y[i]


@kernel
def divide_by_constant_zero(out) -> None:
    out[0] = 1 // 0


@kernel
def add_out_of_range_literal(x, out) -> None:
    for i in items(x):
        out[i] = x[i] + 300


def refused(level: str, name: str, error: type[Exception], fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError that is also `error`, with `fragment` in its message."""
    try:
        launch()
    except CaptureError as caught:
        assert isinstance(caught, error), f"{name} is a {type(caught).__name__}, not a {error.__name__}"
        assert fragment in str(caught), str(caught)
        log.info("%s %s refused at capture as %s: %s", level, name, error.__name__, fragment)
    else:
        raise AssertionError(f"expected {error.__name__} for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        constants = np.zeros(2, np.int32)
        python_floor_constants(constants, launch=Items(1))
        assert constants.tolist() == [-7 // 3, -7 % 3] == [-3, 2]
        log.info("%s -7 // 3 and -7 %% 3 fold to %s, Python's floor results", level, constants.tolist())

        x = np.array([-7, 7, -8, 9], np.int32)
        y = np.array([3, -3, 3, 4], np.int32)
        quotient = np.zeros(4, np.int32)
        floor_divide_parameters(x, y, quotient)
        np.testing.assert_array_equal(
            quotient, np.array([x_ // y_ for x_, y_ in zip(x.tolist(), y.tolist(), strict=True)])
        )
        log.info("%s x // y on two parameters floors like Python: %s", level, quotient.tolist())

        refused(
            level,
            "a constant division by zero",
            ZeroDivisionError,
            "division by a constant zero",
            lambda: divide_by_constant_zero(np.zeros(1, np.int32)),
        )
        refused(
            level,
            "a u8 plus an out-of-range literal",
            OverflowError,
            "literal 300 does not fit u8",
            lambda: add_out_of_range_literal(np.zeros(2, np.uint8), np.zeros(2, np.uint8)),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
