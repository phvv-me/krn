"""A Python literal adopts the tensor's dtype, and two typed operands of different dtypes never combine implicitly

`f16 + 1` is an f16 result, since the 1 is a literal and takes the dtype it meets. A literal that does not fit that
dtype is refused at capture by name, so `i8 + 200` and `u8 + (-1)` never wrap, and `f16 + 70000.0` is out of range.
A literal that only rounds is accepted: 2049 becomes 2048 in f16. Two typed operands never combine implicitly, so i32
with f32, i8 with u8, and a zero-dimensional f16 parameter with an f32 tensor each raise `dtype mismatch in `+``, and
the explicit conversion named in the message fixes it. Not shown: an element 127 plus a literal 1 overflowing an i8 at
run time, which the checked lowering of #num-divzero-lowering owns.

Milestone: 1
Topics: literals, promotion, dtype mismatch, capture refusals
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.errors import CaptureError, TargetError

log = logging.getLogger("127_language_promote_literals_and_refuse_mixed_types")


@kernel
def plus_one(x: T.vf16, out: T.vf16) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1


@kernel
def plus_2049(x: T.vf16, out: T.vf16) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 2049


@kernel
def plus_200(x: T.vi8, out: T.vi8) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 200


@kernel
def minus_one(x: T.vu8, out: T.vu8) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + (-1)


@kernel
def plus_big(x: T.vf16, out: T.vf16) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 70000.0


@kernel
def i32_plus_f32(x: T.vi32, y: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + y[i]


@kernel
def i8_plus_u8(x: T.vi8, y: T.vu8, out: T.vi8) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + y[i]


@kernel
def scalar_f16_plus_f32(s: T.f16, x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = s + x[i]


@kernel
def scalar_f16_plus_f16(s: T.f16, x: T.vf16, out: T.vf16) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + s


@kernel
def i32_plus_f32_converted(x: T.vi32, y: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = T.f32(x[i]) + y[i]


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`; capture runs before any device write."""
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
    level = f"[device {device.target.arch}]"
    x = np.array([1.5, 2.0, 3.0], np.float16)

    out = np.zeros(3, np.float16)
    plus_one[device](x, out)
    assert out.dtype == np.float16
    np.testing.assert_array_equal(out, x + np.float16(1))
    log.info("%s f16 + 1 keeps f16: %s", level, out.tolist())

    rounded = np.zeros(1, np.float16)
    plus_2049[device](np.zeros(1, np.float16), rounded)
    np.testing.assert_array_equal(rounded, np.array([2048], np.float16))
    log.info("%s f16 + 2049 rounds to %s, which is accepted", level, rounded.tolist())

    refused(
        level,
        "i8 + 200",
        "literal 200 does not fit i8",
        lambda: plus_200[device](np.zeros(3, np.int8), np.zeros(3, np.int8)),
    )
    refused(
        level,
        "u8 + (-1)",
        "literal -1 does not fit u8",
        lambda: minus_one[device](np.zeros(3, np.uint8), np.zeros(3, np.uint8)),
    )
    refused(
        level,
        "f16 + 70000.0",
        "literal 70000.0 does not fit f16",
        lambda: plus_big[device](x, np.zeros(3, np.float16)),
    )
    refused(
        level,
        "i32 + f32",
        "dtype mismatch in `+`: i32 and f32; int to float",
        lambda: i32_plus_f32[device](np.zeros(2, np.int32), np.zeros(2, np.float32), np.zeros(2, np.float32)),
    )
    refused(
        level,
        "i8 + u8",
        "dtype mismatch in `+`: i8 and u8; convert one side",
        lambda: i8_plus_u8[device](np.zeros(2, np.int8), np.zeros(2, np.uint8), np.zeros(2, np.int8)),
    )
    refused(
        level,
        "zero-dimensional f16 + f32 tensor",
        "dtype mismatch in `+`: f16 and f32; convert one side",
        lambda: scalar_f16_plus_f32[device](np.float16(1.0), np.zeros(2, np.float32), np.zeros(2, np.float32)),
    )

    scalar = np.zeros(3, np.float16)
    try:
        scalar_f16_plus_f16[device](np.float16(1.0), x, scalar)
    except TargetError as error:
        assert "a f16 scalar argument is not available" in str(error), str(error)
        log.info("%s a zero-dimensional f16 argument is refused by the target: no C type for the host call", level)
    else:
        np.testing.assert_array_equal(scalar, x + np.float16(1))
        log.info("%s a zero-dimensional f16 next to an f16 tensor is typed and adds 1", level)

    converted = np.zeros(2, np.float32)
    i32_plus_f32_converted[device](np.array([1, 2], np.int32), np.array([0.5, 0.25], np.float32), converted)
    np.testing.assert_array_equal(converted, np.array([1.5, 2.25], np.float32))
    log.info("%s T.f32(x) converts one side and the sum is %s", level, converted.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
