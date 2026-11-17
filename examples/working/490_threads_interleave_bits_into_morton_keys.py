"""Morton keys: interleave the bits of two coordinates, and split a key back into them

`interleave_bits(even, odd)` puts the bits of `even` at the even positions of a word twice as wide and the bits of
`odd` at the odd positions, so a u8 pair gives a u16, a u16 pair a u32 and a u32 pair a u64. `morton2(x, y)` is the
same key of two coordinates, and `deinterleave_bits(key)` is the inverse that returns the pair. Every device runs the
shift, or and mask route, which no target replaces with an instruction, and each result must equal a loop over the bit
positions in Python ints, bit for bit, with the inverse recovering every coordinate.

Milestone: 4
Topics: bit operations, Morton codes, Z-order keys, interleave, deinterleave
Needs: 485_threads_count_and_locate_bits
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T

log = logging.getLogger("490_threads_interleave_bits_into_morton_keys")


@kernel
def interleave8(even: Vector[T.u8], odd: Vector[T.u8], key: Vector[T.u16]) -> None:
    for i in items(even.shape[0]):
        key[i] = math.interleave_bits(even[i], odd[i])


@kernel
def interleave16(even: Vector[T.u16], odd: Vector[T.u16], key: Vector[T.u32]) -> None:
    for i in items(even.shape[0]):
        key[i] = math.interleave_bits(even[i], odd[i])


@kernel
def morton32(x: Vector[T.u32], y: Vector[T.u32], key: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        key[i] = math.morton2(x[i], y[i])


@kernel
def split64(key: Vector[T.u64], x: Vector[T.u32], y: Vector[T.u32]) -> None:
    for i in items(key.shape[0]):
        low, high = math.deinterleave_bits(key[i])
        x[i] = low
        y[i] = high


def expected_key(even: int, odd: int, width: int) -> int:
    """The key of one pair, a bit position at a time: bit i of `even` lands at 2i and bit i of `odd` at 2i + 1."""
    return sum(((even >> i) & 1) << (2 * i) | ((odd >> i) & 1) << (2 * i + 1) for i in range(width))


def coordinates(dtype: type[np.unsignedinteger], width: int, count: int, seed: int) -> np.ndarray:
    """Random coordinates of `dtype` led by zero, one, the top bit and all ones."""
    values = np.random.default_rng(seed).integers(0, 2**width, count, dtype=np.uint64).astype(dtype)
    values[:4] = [0, 1, 2 ** (width - 1), 2**width - 1]
    return values


def main() -> None:
    even8, odd8 = coordinates(np.uint8, 8, 256, 490), coordinates(np.uint8, 8, 256, 491)
    even16, odd16 = coordinates(np.uint16, 16, 1024, 492), coordinates(np.uint16, 16, 1024, 493)
    x, y = coordinates(np.uint32, 32, 1024, 494), coordinates(np.uint32, 32, 1024, 495)
    want8 = [expected_key(int(a), int(b), 8) for a, b in zip(even8, odd8, strict=True)]
    want16 = [expected_key(int(a), int(b), 16) for a, b in zip(even16, odd16, strict=True)]
    want32 = [expected_key(int(a), int(b), 32) for a, b in zip(x, y, strict=True)]
    for device in krn.devices():
        arch = device.target.arch
        key8 = np.zeros(even8.size, np.uint16)
        interleave8[device](even8, odd8, key8, launch=Items(even8.size))
        assert key8.tolist() == want8, f"{arch}: u8 keys disagree with the bit loop"
        key16 = np.zeros(even16.size, np.uint32)
        interleave16[device](even16, odd16, key16, launch=Items(even16.size))
        assert key16.tolist() == want16, f"{arch}: u16 keys disagree with the bit loop"
        key32 = np.zeros(x.size, np.uint64)
        morton32[device](x, y, key32, launch=Items(x.size))
        assert key32.tolist() == want32, f"{arch}: u32 Morton keys disagree with the bit loop"
        back_x, back_y = np.zeros_like(x), np.zeros_like(y)
        split64[device](key32, back_x, back_y, launch=Items(key32.size))
        assert back_x.tolist() == x.tolist(), f"{arch}: deinterleave lost the even bits"
        assert back_y.tolist() == y.tolist(), f"{arch}: deinterleave lost the odd bits"
        log.info("[device %s] u8, u16 and u32 keys equal the bit loop, and deinterleave returns every coordinate", arch)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
