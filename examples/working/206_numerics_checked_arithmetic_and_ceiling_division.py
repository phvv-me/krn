"""Ceiling division, checked multiplication and an f16 sum that leaves its type's range, each checked against Python

`math.cdiv` rounds a quotient up, and matches Python's `-(-a // b)` for every sign, while the one quotient that does not
fit its type, the smallest signed integer divided by -1, fails with an `OverflowError` at the lane that computed it.
`math.checked_mul` names its overflow: the lane that multiplies 100 by 3 in an 8-bit integer fails and the lanes that do
not overflow keep their results. A row sum whose result is outside the range of its declared f16 result is infinite,
and a row whose sum fits keeps its value. Each delivered error is checked by its class and its message.

Milestone: 1
Topics: ceiling division, integer overflow, checked arithmetic, failing lanes keep their writes, f16 range
Needs: 200_numerics_count_bits_and_use_scalar_math
"""

import logging
from functools import partial

import numpy as np

import krn
from krn import Items, block, grid, host, items, kernel, math
from krn import types as T

log = logging.getLogger("206_numerics_checked_arithmetic_and_ceiling_division")


@kernel
def ceil_div(a: T.vi32, b: T.vi32, out: T.vi32) -> None:
    for i in items(out.shape[0]):
        out[i] = math.cdiv(a[i], b[i])


@kernel
def checked_scale(x: T.vi8, out: T.vi8) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = math.checked_mul(x[i], T.i8(3))


@kernel
def row_sum(x: T.mf16, out: T.vf16) -> None:
    rows, cols = block.tile(1, 2)
    out[rows] = x[rows, cols].sum(axis=1, D=T.f16)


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
        level = f"[device {device.target.arch}]"

        a = np.array([9, 8, -7, 7], np.int32)
        b = np.array([4, 4, 3, -1], np.int32)
        quotients = krn.zeros(4, dtype=T.i32, device=device)
        ceil_div[device](krn.tensor(a, device=device), krn.tensor(b, device=device), quotients)
        want = np.array([-(-x // y) for x, y in zip(a.tolist(), b.tolist(), strict=True)], np.int32)  # Python's cdiv
        np.testing.assert_array_equal(quotients.numpy(), want)
        log.info("%s cdiv: 9/4 -> 3, 8/4 -> 2, -7/3 -> -2, 7/-1 -> -7: %s", level, quotients.numpy().tolist())

        error = delivered(
            device,
            OverflowError,
            partial(
                ceil_div[device],
                krn.tensor(np.array([np.iinfo(np.int32).min], np.int32), device=device),
                krn.tensor(np.array([-1], np.int32), device=device),
                krn.zeros(1, dtype=T.i32, device=device),
            ),
        )
        assert str(error) == "i32 division overflows", str(error)
        log.info("%s the smallest signed integer over -1 fails its lane: %s", level, error)

        x = krn.tensor(np.array([10, 100, 3], np.int8), device=device)  # 100 * 3 overflows an 8-bit integer
        out = krn.zeros(3, dtype=T.i8, device=device)
        error = delivered(device, OverflowError, partial(checked_scale[device], x, out, launch=Items(3)))
        assert str(error) == "i8 multiplication overflows", str(error)
        np.testing.assert_array_equal(out.numpy(), np.array([30, 0, 9], np.int8))
        log.info("%s checked_mul: lane 1 failed, lanes 0 and 2 kept 30 and 9: %s", level, out.numpy().tolist())

        rows = krn.tensor(np.array([[60000.0, 60000.0], [1000.0, 2000.0]], np.float16), device=device)
        sums = krn.zeros(2, dtype=T.f16, device=device)
        row_sum[device](rows, sums)
        device.sync()
        np.testing.assert_array_equal(sums.numpy(), np.array([np.inf, 3000.0], np.float16))
        log.info("%s f16 row sums: 120000 is outside f16 and gives inf, 3000 stays: %s", level, sums.numpy().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
