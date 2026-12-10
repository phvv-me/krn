"""
A fixed extent in an annotation is a promise the launch checks, and a dynamic extent accepts any size

An annotation like `Matrix[T.f16, 4, 8]` names the rows and columns a kernel was written for, and the launcher checks
each argument against it before the device runs: a (5, 8) array is refused with a TypeError that names the argument and
the extent it breaks. An `int` axis accepts any extent, and the same kernel runs on (4, 8) and (3, 8) arrays. The
runtime check is the only one an example can make; the static checks of `ty` and `pyrefly` live in the type-checker
harness. Not shown: the refusal of a symbolic extent at capture, which no example here can write without a lint error,
so it is recorded as a finding and not asserted.

Milestone: 1
Topics: fixed extents, dynamic extents, launch-time shape checks, symbolic shapes refused
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import Matrix, block, kernel
from krn import types as T

log = logging.getLogger("102_language_refuse_a_launch_that_breaks_a_fixed_extent")


@kernel
def copy_fixed(x: Matrix[T.f16, T.L[4], T.L[8]], out: Matrix[T.f16, T.L[4], T.L[8]]) -> None:
    rows, cols = block.tile(1, 8)
    out[rows, cols] = x[rows, cols]


@kernel
def copy_dynamic(x: T.mf16, out: T.mf16) -> None:
    rows, cols = block.tile(1, 8)
    out[rows, cols] = x[rows, cols]


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            try:
                copy_fixed(np.zeros((5, 8), np.float16), np.zeros((4, 8), np.float16))
            except TypeError as error:
                assert "`x`" in str(error) and "4" in str(error), str(error)
                log.info("%s a (5, 8) array for Matrix[T.f16, 4, 8] is refused: %s", level, error)
            else:
                raise AssertionError("a (5, 8) array passed the fixed extent 4")

            for rows in (4, 3):
                source = np.arange(rows * 8, dtype=np.float16).reshape(rows, 8)
                target = np.zeros((rows, 8), np.float16)
                copy_dynamic(source, target)
                np.testing.assert_array_equal(target, source)
            log.info("%s the dynamic extent takes (4, 8) and (3, 8) arrays alike", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
