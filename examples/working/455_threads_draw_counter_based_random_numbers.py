"""Philox-4x32-10 random numbers on the card: the published Random123 vectors, then 2000 seeded blocks, bit for bit

`rng.philox4x32(c0, c1, c2, c3, k0, k1, word)` returns one 32-bit word of the block that a counter and a key name, so
the four words of a block are four calls. A block depends only on its arguments, so every thread draws its own number
from its index with no shared state. The three known-answer blocks are the vectors Random123 publishes for
Philox4x32-10 (an all-zero block, an all-ones block and the digits of pi and e). The 2000 random blocks are checked
against an independent oracle written with Python integers, so every word matches bit for bit.

Milestone: 4
Topics: counter-based random numbers, Philox, known-answer vectors, one draw per thread
Needs: 430_threads_reduce_and_scan_with_cooperative_groups
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, items, kernel, rng
from krn import types as T

log = logging.getLogger("455_threads_draw_counter_based_random_numbers")
MASK = 0xFFFFFFFF
ROUNDS = 10
MULTIPLIERS = (0xD2511F53, 0xCD9E8D57)
BUMPS = (0x9E3779B9, 0xBB67AE85)
KNOWN_ANSWERS = (
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((MASK,) * 4, (MASK, MASK), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
)


@kernel
def draw(
    c0: Vector[T.u32],
    c1: Vector[T.u32],
    c2: Vector[T.u32],
    c3: Vector[T.u32],
    k0: Vector[T.u32],
    k1: Vector[T.u32],
    w0: Vector[T.u32],
    w1: Vector[T.u32],
    w2: Vector[T.u32],
    w3: Vector[T.u32],
) -> None:
    for i in items(c0.shape[0]):
        w0[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 0)
        w1[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 1)
        w2[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 2)
        w3[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 3)


def oracle(counter: tuple[int, ...], key: tuple[int, ...]) -> tuple[int, ...]:
    """Philox-4x32-10 over Python integers, from the round definition of Random123."""
    c, k = list(counter), list(key)
    for round_index in range(ROUNDS):
        if round_index:
            k = [(k[0] + BUMPS[0]) & MASK, (k[1] + BUMPS[1]) & MASK]
        p0, p1 = MULTIPLIERS[0] * c[0], MULTIPLIERS[1] * c[2]
        c = [((p1 >> 32) ^ c[1] ^ k[0]) & MASK, p1 & MASK, ((p0 >> 32) ^ c[3] ^ k[1]) & MASK, p0 & MASK]
    return tuple(c)


def run(device, counters: np.ndarray, keys: np.ndarray) -> np.ndarray:
    columns = [np.ascontiguousarray(counters[:, j]) for j in range(4)]
    key_columns = [np.ascontiguousarray(keys[:, j]) for j in range(2)]
    words = [np.zeros(counters.shape[0], np.uint32) for _ in range(4)]
    draw[device](*columns, *key_columns, *words, launch=Items(counters.shape[0]))
    return np.stack(words, axis=1)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    known_counters = np.array([c for c, _, _ in KNOWN_ANSWERS], np.uint32)
    known_keys = np.array([k for _, k, _ in KNOWN_ANSWERS], np.uint32)
    got = run(device, known_counters, known_keys)
    want = np.array([answer for _, _, answer in KNOWN_ANSWERS], np.uint32)
    np.testing.assert_array_equal(got, want)
    log.info("%s the three Random123 Philox4x32-10 vectors match bit for bit", level)

    rng_seed = np.random.default_rng(0)
    counters = rng_seed.integers(0, 2**32, (2000, 4), dtype=np.uint32)
    keys = rng_seed.integers(0, 2**32, (2000, 2), dtype=np.uint32)
    got = run(device, counters, keys)
    want = np.array(
        [oracle(tuple(map(int, c)), tuple(map(int, k))) for c, k in zip(counters.tolist(), keys.tolist(), strict=True)],
        np.uint32,
    )
    np.testing.assert_array_equal(got, want)
    log.info("%s 2000 seeded blocks agree with the Python-integer oracle in all four words", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
