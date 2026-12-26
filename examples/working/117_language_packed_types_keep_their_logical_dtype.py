"""
A packed tensor reports its logical type, not its storage word, and a kernel refuses the other storage word

An int4 host array uploads packed and reads back as the logical type `int4`, and a device allocation of four-element
int8 words reports `i8x4` rather than the uint32 that stores it, so a logical type survives the trip to the device. A
kernel typed over `u32` words refuses an `i8x4` argument by name instead of reading it as plain words. Allocating an
unpacked uint4 array on the device is refused with the reason and the host copy that works. Not shown: the frozen
`Storage` record the item names, since the tensors expose no `.storage` attribute on this Mac (recorded as a finding),
and the CUDA lane, which runs on silo.

Milestone: 1
Topics: logical dtype, packed storage words, i8x4 allocation, refusal by name, host copies of packed arrays
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import block, kernel
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("117_language_packed_types_keep_their_logical_dtype")


@kernel
def copy_words(x: T.mu32, out: T.mu32) -> None:
    rows, cols = block.tile(1, 8)
    out[rows, cols] = x[rows, cols]


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            values = krn.tensor(np.array([-3, -2, -1, 0, 1, 2, 3, -3, 0], dtype=ml_dtypes.int4))
            assert values.dtype is T.i4, values.dtype
            log.info("%s an int4 upload of nine values reports the logical type %s", level, values.dtype)

            words = krn.empty((2, 8), dtype=T.i8x4)
            assert words.dtype is T.i8x4, words.dtype
            log.info("%s a device allocation of i8x4 words reports %s, not uint32", level, words.dtype)

            try:
                copy_words(words, krn.empty((2, 8), dtype=T.u32))
            except TypeError as error:
                assert "i8x4" in str(error) and "u32" in str(error), str(error)
                log.info("%s an i8x4 argument for a u32 kernel is refused by name: %s", level, error)
            else:
                raise AssertionError("an i8x4 argument was read as u32 words")

            try:
                krn.empty(8, dtype=T.u4)
            except TargetError as error:
                assert "u4" in str(error) and "host copy" in str(error), str(error)
                log.info("%s an unpacked uint4 allocation is refused with the host copy to make: %s", level, error)
            else:
                raise AssertionError("a device u4 allocation was accepted")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
