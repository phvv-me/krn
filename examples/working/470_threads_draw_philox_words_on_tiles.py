"""Philox-4x32-10 words drawn on whole tiles of a ragged matrix, every word checked bit for bit

`rng.philox4x32_block` takes tiles as well as scalars, so one call draws four words per tile element. The kernel
loads the four counter words and the two key words as tiles, draws each block and stores its words as four
matrices. The matrices are 100 by 70, so the 32 by 32 tiles leave ragged edges, and every element of every word equals
the Python-integer oracle of the Random123 definition.

Milestone: 4
Topics: counter-based random numbers, tiles, ragged edges, one draw per element
Needs: 455_threads_draw_counter_based_random_numbers
"""

import logging

import numpy as np

import krn
from krn import T, block, kernel, rng

log = logging.getLogger("470_threads_draw_philox_words_on_tiles")
ROWS, COLS = 100, 70
MASK = 0xFFFFFFFF


@kernel
def draw_tiles(
    c0: T.mu32,
    c1: T.mu32,
    c2: T.mu32,
    c3: T.mu32,
    k0: T.mu32,
    k1: T.mu32,
    w0: T.mu32,
    w1: T.mu32,
    w2: T.mu32,
    w3: T.mu32,
) -> None:
    rows, cols = block.tile(32, 32)
    a, b = c0[rows, cols], c1[rows, cols]
    e, f = c2[rows, cols], c3[rows, cols]
    g, h = k0[rows, cols], k1[rows, cols]
    a0, a1, a2, a3 = rng.philox4x32_block(a, b, e, f, g, h)
    w0[rows, cols] = a0
    w1[rows, cols] = a1
    w2[rows, cols] = a2
    w3[rows, cols] = a3


def oracle(counter: list[int], key: list[int]) -> list[int]:
    """The four words of one Philox-4x32-10 block, from the round definition of Random123 over Python integers."""
    c, k = list(counter), list(key)
    for round_index in range(10):
        if round_index:
            k = [(k[0] + 0x9E3779B9) & MASK, (k[1] + 0xBB67AE85) & MASK]
        p0, p1 = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [((p1 >> 32) ^ c[1] ^ k[0]) & MASK, p1 & MASK, ((p0 >> 32) ^ c[3] ^ k[1]) & MASK, p0 & MASK]
    return c


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng_host = np.random.default_rng(5)
    counters = [rng_host.integers(0, 2**32, (ROWS, COLS), dtype=np.uint32) for _ in range(4)]
    keys = [rng_host.integers(0, 2**32, (ROWS, COLS), dtype=np.uint32) for _ in range(2)]
    outputs = [np.zeros((ROWS, COLS), np.uint32) for _ in range(4)]
    draw_tiles(*counters, *keys, *outputs)
    for word, out in enumerate(outputs):
        want = np.zeros((ROWS, COLS), np.uint32)
        for r in range(ROWS):
            for c in range(COLS):
                block_words = oracle([int(m[r, c]) for m in counters], [int(m[r, c]) for m in keys])
                want[r, c] = block_words[word]
        np.testing.assert_array_equal(out, want, err_msg=f"word {word}")
    log.info("%s four words of %d x %d Philox blocks drawn on 32 x 32 tiles agree with the oracle", level, ROWS, COLS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
