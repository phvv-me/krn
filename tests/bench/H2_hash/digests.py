"""MD5 and SHA-256 for eager array implementations, their constants computed from their definitions."""

import math
from functools import cache, reduce
from operator import or_

M32 = 0xFFFFFFFF
MD5_SHIFTS = (7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21)  # four a round, each round's own four
MD5_START = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)


@cache
def _md5_constants() -> list[int]:
    return [int(abs(math.sin(i + 1)) * 2**32) & M32 for i in range(64)]


@cache
def _sha256_constants() -> tuple[list[int], list[int]]:
    """SHA-256's round constants and start.

    They are the first 32 bits of the fractional parts of the cube and square roots of the first primes."""

    def root_bits(prime: int, degree: int) -> int:
        scaled, low, high = prime << (degree * 32), 0, 1 << 40
        while low < high:
            mid = (low + high + 1) // 2
            low, high = (mid, high) if mid**degree <= scaled else (low, mid - 1)
        return low & M32

    primes = [p for p in range(2, 312) if all(p % q for q in range(2, p))]
    return [root_bits(p, 3) for p in primes[:64]], [root_bits(p, 2) for p in primes[:8]]


class Digests:
    """MD5 and SHA-256 of every row at once, on one column of 32-bit words at a time.

    Every sum is masked to 32 bits, so an array of wrapping uint32 and one of int64 held below 2^32 give the same bits.
    full(like, value) is a column of value for each row of like, stack(columns) joins columns into (rows, columns), and
    message(rows, tail) appends the tail's bytes to every row, in the array's word type."""

    @staticmethod
    def _left(value, shift: int):
        return ((value << shift) | (value >> (32 - shift))) & M32

    @staticmethod
    def _right(value, shift: int):
        return ((value >> shift) | (value << (32 - shift))) & M32

    def __init__(self, full, stack, message):
        self.full = full
        self.stack = stack
        self.message = message

    def _words(self, rows, *, big: bool):
        """The 32-bit words of each row padded as MD5 and SHA pad, shape (rows, words).

        The row, 0x80, zeros, and the bit length in the last eight bytes, big-endian for SHA and little-endian for
        MD5."""
        width = rows.shape[1]
        total = (width + 8 + 64) // 64 * 64
        tail = b"\x80" + bytes(total - width - 9) + (8 * width).to_bytes(8, "big" if big else "little")
        message = self.message(rows, tail).reshape(len(rows), total // 4, 4)
        order = (24, 16, 8, 0) if big else (0, 8, 16, 24)
        return reduce(or_, (message[:, :, k] << shift for k, shift in enumerate(order)))

    def md5(self, rows):
        """MD5 of each row as its four little-endian words, shape (rows, 4), a block at a time."""
        words, constants = self._words(rows, big=False), _md5_constants()
        state = [self.full(rows, v) for v in MD5_START]
        for block in range(0, words.shape[1], 16):
            a, b, c, d = state
            for i in range(64):
                mixed = ((b & c) | (~b & d), (d & b) | (~d & c), b ^ c ^ d, c ^ ((b | ~d) & M32))[i // 16]
                read = (i, 5 * i + 1, 3 * i + 5, 7 * i)[i // 16] % 16
                total = (a + mixed + constants[i] + words[:, block + read]) & M32
                a, b, c, d = d, (b + self._left(total, MD5_SHIFTS[i // 16 * 4 + i % 4])) & M32, b, c
            state = [(old + new) & M32 for old, new in zip(state, (a, b, c, d), strict=True)]
        return self.stack(state)

    def sha256(self, rows):
        """SHA-256 of each row as its eight big-endian words, shape (rows, 8), a block at a time."""
        words, (constants, start) = self._words(rows, big=True), _sha256_constants()
        state = [self.full(rows, v) for v in start]
        for block in range(0, words.shape[1], 16):
            schedule = [words[:, block + t] for t in range(16)]
            for t in range(16, 64):
                low, high = schedule[t - 15], schedule[t - 2]
                spread0 = self._right(low, 7) ^ self._right(low, 18) ^ (low >> 3)
                spread1 = self._right(high, 17) ^ self._right(high, 19) ^ (high >> 10)
                schedule.append((spread1 + schedule[t - 7] + spread0 + schedule[t - 16]) & M32)
            a, b, c, d, e, f, g, h = state
            for t in range(64):
                first = (
                    h
                    + (self._right(e, 6) ^ self._right(e, 11) ^ self._right(e, 25))
                    + ((e & f) ^ (~e & g))
                    + constants[t]
                    + schedule[t]
                )
                second = (self._right(a, 2) ^ self._right(a, 13) ^ self._right(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))
                a, b, c, d, e, f, g, h = (first + second) & M32, a, b, c, (d + first) & M32, e, f, g
            state = [(old + new) & M32 for old, new in zip(state, (a, b, c, d, e, f, g, h), strict=True)]
        return self.stack(state)
