"""Hash steps shared by eager array implementations. All word operations run on the input device."""

from functools import cache

import numpy as np


class XXH64:
    def __init__(self, primes, rotate, shift, as_words):
        self.p1, self.p2, self.p3, self.p4, self.p5 = primes
        self.rotate = rotate
        self.shift = shift
        self.as_words = as_words

    def _round(self, state, word):
        return self.rotate(state + word * self.p2, 31) * self.p1

    def _word(self, state, word):
        return self.rotate(state ^ self._round(0, word), 27) * self.p1 + self.p4

    def _finish(self, state):
        state = (state ^ self.shift(state, 33)) * self.p2
        state = (state ^ self.shift(state, 29)) * self.p3
        return state ^ self.shift(state, 32)

    def key(self, keys, seed):
        return self._finish(self._word(seed + self.p5 + 8, keys))

    def _stripes(self, words, seed):
        lanes = [seed + self.p1 + self.p2, seed + self.p2, seed, seed - self.p1]
        for col in range(0, words.shape[1], 4):
            lanes = [self._round(lane, words[:, col + i]) for i, lane in enumerate(lanes)]
        state = sum(self.rotate(lane, shift) for lane, shift in zip(lanes, (1, 7, 12, 18), strict=True))
        for lane in lanes:
            state = (state ^ self._round(0, lane)) * self.p1 + self.p4
        return state

    def rows(self, rows, seed):
        width = rows.shape[1]
        word_end = width // 8 * 8
        state = seed + self.p5 + width
        if word_end:
            words = self.as_words(rows[:, :word_end], 8)
            stripe_words = width // 32 * 4
            if stripe_words:
                state = self._stripes(words[:, :stripe_words], seed) + width
            for col in range(stripe_words, words.shape[1]):
                state = self._word(state, words[:, col])
        if width % 8 >= 4:
            four = self.as_words(rows[:, word_end : word_end + 4], 4)[:, 0]
            state = self.rotate(state ^ (four * self.p1), 23) * self.p2 + self.p3
        for col in range(width // 4 * 4, width):
            byte = self.as_words(rows[:, col : col + 1], 1)[:, 0]
            state = self.rotate(state ^ (byte * self.p5), 11) * self.p1
        return self._finish(state)


@cache
def crc_table() -> np.ndarray:
    crc = np.arange(256, dtype=np.uint32)
    for _ in range(8):
        crc = (crc >> 1) ^ ((crc & 1) * np.uint32(0xEDB88320))
    return crc


def crc_positions(length: int) -> np.ndarray:
    """Contribution of each byte value at each position, excluding the CRC of the zero block."""
    positions = np.empty((length, 256), np.uint32)
    table = row = crc_table()
    for pos in reversed(range(length)):
        positions[pos] = row
        row = table[row & 255] ^ (row >> 8)
    return positions


def xor_columns(crc, part):
    while part.shape[1] > 1:
        pairs = part.shape[1] // 2 * 2
        if pairs < part.shape[1]:
            crc = crc ^ part[:, -1]
        part = part[:, :pairs:2] ^ part[:, 1:pairs:2]
    return crc ^ part[:, 0]
