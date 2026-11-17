"""`math.cdiv` rounds a quotient up on every device for every sign, and the one quotient that does not fit fails its
lane

A ceiling division over a block of lanes gives 9 / 4 = 3, 8 / 4 = 2, -7 / 3 = -2 and 7 / -1 = -7, the values Python
gives for `-(-a // b)`. The smallest i32 divided by -1 is the one quotient that does not fit its type, so the lane that
computes it fails with an OverflowError and the other lanes keep their results. The example checks every lane against
Python's integers on each device the session lists.

Milestone: 2
Topics: ceiling division, sign cases, integer overflow in one lane, lanes that keep their results
Needs: 206_numerics_checked_arithmetic_and_ceiling_division
"""

import logging
from functools import partial

import numpy as np

import krn
from krn import Items, Vector, grid, host, kernel, math
from krn import types as T

log = logging.getLogger("226_numerics_ceiling_division_on_every_device")


@kernel
def ceil_div(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < a.shape[0]:
        out[i] = math.cdiv(a[i], b[i])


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
        check(device)


def check(device: krn.host.Device) -> None:
    minimum = -(2**31)
    level = f"[device {device.target.arch}]"
    a = np.array([9, 8, -7, 7], np.int32)
    b = np.array([4, 4, 3, -1], np.int32)
    out = krn.zeros(4, dtype=T.i32, device=device)
    ceil_div[device](krn.tensor(a, device=device), krn.tensor(b, device=device), out, launch=Items(4))
    device.sync()
    want = np.array([-(-x // y) for x, y in zip(a.tolist(), b.tolist(), strict=True)], np.int32)
    np.testing.assert_array_equal(out.numpy(), want)
    log.info("%s cdiv: 9/4 -> 3, 8/4 -> 2, -7/3 -> -2, 7/-1 -> -7: %s", level, out.numpy().tolist())

    a = np.array([5, minimum, 1, 2], np.int32)
    b = np.array([2, -1, 1, 2], np.int32)
    out = krn.zeros(4, dtype=T.i32, device=device)
    error = delivered(
        device,
        OverflowError,
        partial(ceil_div[device], krn.tensor(a, device=device), krn.tensor(b, device=device), out, launch=Items(4)),
    )
    assert "i32 division overflows" in str(error), str(error)
    log.info("%s the smallest i32 over -1 fails its lane: %s", level, str(error))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
