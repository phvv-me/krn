"""A Python literal adopts the tensor's dtype, an integer meeting a float converts as in C, and two types combine
implicitly only where one holds the other

`f16 + 1` is an f16 result, since the 1 is a literal and takes the dtype it meets. A literal that does not fit that
dtype is refused at capture by name, so `i8 + 200` and `u8 + (-1)` never wrap, and `f16 + 70000.0` is out of range. A
literal that only rounds is accepted: 2049 becomes 2048 in f16. An integer meeting a float converts to the float's type,
by C's usual arithmetic conversions, so i32 + f32 and i32 + 1.5 are f32 sums. Two floats or two integers join in the
wider type where it holds the other (CONTRIBUTING rule 53). Where neither holds the other, i8 with u8 and f16 with bf16
each raise `dtype mismatch in `+``, and the explicit conversion named in the message fixes it. Not shown: an element 127
plus a literal 1 overflowing an i8 at run time, which the checked lowering of #num-divzero-lowering owns.

Milestone: 1
Topics: literals, promotion, dtype mismatch, capture refusals
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import items, kernel, testing
from krn import types as T
from krn.errors import CaptureError, TargetError

log = logging.getLogger("127_language_promote_literals_and_refuse_mixed_types")


@kernel
def plus_one(x: T.vf16, out: T.vf16) -> None:
    for i in items(x):
        out[i] = x[i] + 1


@kernel
def plus_one_half(x: T.vi32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + 1.5


@kernel
def plus_2049(x: T.vf16, out: T.vf16) -> None:
    for i in items(x):
        out[i] = x[i] + 2049


@kernel
def plus_200(x: T.vi8, out: T.vi8) -> None:
    for i in items(x):
        out[i] = x[i] + 200


@kernel
def minus_one(x: T.vu8, out: T.vu8) -> None:
    for i in items(x):
        out[i] = x[i] + (-1)


@kernel
def plus_big(x: T.vf16, out: T.vf16) -> None:
    for i in items(x):
        out[i] = x[i] + 70000.0


@kernel
def i32_plus_f32(x: T.vi32, y: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]


@kernel
def i8_plus_u8(x: T.vi8, y: T.vu8, out: T.vi8) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]


@kernel
def f16_plus_bf16(x: T.vf16, y: T.vbf16, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]


@kernel
def scalar_f16_plus_f16(s: T.f16, x: T.vf16, out: T.vf16) -> None:
    for i in items(x):
        out[i] = x[i] + s


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = np.array([1.5, 2.0, 3.0], np.float16)

        out = np.zeros(3, np.float16)
        plus_one(x, out)
        assert out.dtype == np.float16
        np.testing.assert_array_equal(out, x + np.float16(1))
        log.info("%s f16 + 1 keeps f16: %s", level, out.tolist())

        halves = np.zeros(2, np.float32)
        plus_one_half(np.array([1, 2], np.int32), halves)
        np.testing.assert_array_equal(halves, np.array([2.5, 3.5], np.float32))
        log.info("%s i32 + 1.5 converts the integer to f32: %s", level, halves.tolist())

        rounded = np.zeros(1, np.float16)
        plus_2049(np.zeros(1, np.float16), rounded)
        np.testing.assert_array_equal(rounded, np.array([2048], np.float16))
        log.info("%s f16 + 2049 rounds to %s, which is accepted", level, rounded.tolist())

        with testing.refuses(CaptureError, "literal 200 does not fit i8"):
            plus_200(np.zeros(3, np.int8), np.zeros(3, np.int8))
        with testing.refuses(CaptureError, "literal -1 does not fit u8"):
            minus_one(np.zeros(3, np.uint8), np.zeros(3, np.uint8))
        with testing.refuses(CaptureError, "literal 70000.0 does not fit f16"):
            plus_big(x, np.zeros(3, np.float16))
        with testing.refuses(CaptureError, "dtype mismatch in `+`: i8 and u8; convert one side"):
            i8_plus_u8(np.zeros(2, np.int8), np.zeros(2, np.uint8), np.zeros(2, np.int8))
        with testing.refuses(CaptureError, "dtype mismatch in `+`: f16 and bf16; convert one side"):
            f16_plus_bf16(np.zeros(2, np.float16), np.zeros(2, ml_dtypes.bfloat16), np.zeros(2, np.float32))

        scalar = np.zeros(3, np.float16)
        try:
            scalar_f16_plus_f16(np.float16(1.0), x, scalar)
        except TargetError as error:
            assert "a f16 scalar argument is not available" in str(error), str(error)
            log.info("%s a zero-dimensional f16 argument is refused by the target: no C type for the host call", level)
        else:
            np.testing.assert_array_equal(scalar, x + np.float16(1))
            log.info("%s a zero-dimensional f16 next to an f16 tensor is typed and adds 1", level)

        converted = np.zeros(2, np.float32)
        i32_plus_f32(np.array([1, 2], np.int32), np.array([0.5, 0.25], np.float32), converted)
        np.testing.assert_array_equal(converted, np.array([1.5, 2.25], np.float32))
        log.info("%s i32 + f32 converts the integer, as C does, and the sum is %s", level, converted.tolist())


if __name__ == "__main__":
    main()
