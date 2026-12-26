"""The lanes of packed 32-bit words, the first lane lowest, read and repacked in closed form.

`quads` are u8x4 and i8x4 words: the word of code c (a 16-bit pattern) has lane 0 = c & 0xFF and lane 1 = c >> 8, so the
65536 codes are every pair of two 8-bit elements, and lanes 2 and 3 are the complements of lanes 0 and 1.

`pairs` are u16x2 and i16x2 words: lane 0 is c and lane 1 is c * 40503 mod 2^16. The multiplier is odd, so the second
lane is a bijection of the first: every 16-bit value is lane 0 of one row and lane 1 of another. The full product of
two 16-bit lanes (2^32 words) is not run: it is 16 GiB of input and as much output.

`floats` are f16x2 and bf16x2 words over the words of `pairs`, each loaded, stored and copied bit for bit; krn refuses
to unpack them (no lane arithmetic on a word whose lanes are floats)."""

import numpy as np

LANES = {"quads": 4, "pairs": 2}


def words_of(codes: np.ndarray, kind: str) -> np.ndarray:
    """The uint32 word of each code."""
    low = codes.astype(np.uint32)
    high = low ^ 0xFFFF if kind == "quads" else (low * 40503) & 0xFFFF
    return low | (high << 16)


def lanes(word: int, count: int, signed: bool) -> list[int]:
    """The `count` lanes of a word, the first lowest, each read as two's complement when `signed`."""
    span = 1 << (32 // count)
    values = [word // span**lane % span for lane in range(count)]
    return [value - span if signed and value >= span // 2 else value for value in values]


def reference(codes: np.ndarray, kind: str) -> np.ndarray:
    """A row a code, exact in float64: the lanes read as unsigned, the word again, the lanes read as signed and the word
    again, or of `floats` the word once per copy (f16x2, bf16x2)."""
    words = words_of(codes, kind).tolist()
    if kind == "floats":
        return np.array([[word, word] for word in words], np.float64)
    count = LANES[kind]
    return np.array([[*lanes(w, count, False), w, *lanes(w, count, True), w] for w in words], np.float64)
