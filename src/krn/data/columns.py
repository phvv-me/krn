import numpy as np

from .._internals.arithmetic import align_up

ALIGNMENT = 64


def padded(array: np.ndarray) -> np.ndarray:
    """A copy of `array` in a buffer whose capacity is a positive multiple of 64 bytes, zero past `array`."""
    per_block = ALIGNMENT // array.itemsize
    buffer = np.zeros(max(per_block, align_up(array.size, per_block)), array.dtype)
    buffer[: array.size] = array
    return buffer


def validity_words(valid: np.ndarray) -> np.ndarray:
    """The `u32` validity words of a boolean array, padded; the bits past its length are zero."""
    return padded(np.packbits(valid, bitorder="little")).view("<u4").astype(np.uint32)


def offsets_array(lengths: np.ndarray) -> np.ndarray:
    """The `i32` offsets of rows with these lengths, `rows + 1` entries then the last offset up to the capacity."""
    total = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    if total[-1] > np.iinfo(np.int32).max:
        raise OverflowError("offsets are i32, so a child holds at most 2**31 - 1 values")
    offsets = padded(total.astype(np.int32))
    offsets[len(total) :] = total[-1]
    return offsets
