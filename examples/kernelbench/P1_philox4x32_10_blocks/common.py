"""Correctness folder P1: Philox-4x32-10 in Python integers, written from the Random123 definition with no library.

Each round multiplies counter words 0 and 2 by 0xD2511F53 and 0xCD9E8D57, keeps the high words, xors them with the other
counter word and a key word, and keeps the low words. The key steps by 0x9E3779B9 and 0xBB67AE85 before every round
after the first. The three Random123 known-answer blocks at 10 rounds are checked first.
"""

import numpy as np

MASK = 0xFFFFFFFF
M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
KNOWN_ANSWERS = (
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((MASK,) * 4, (MASK, MASK), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
)


def philox(counter: tuple[int, ...], key: tuple[int, int]) -> tuple[int, int, int, int]:
    """Philox-4x32-10: ten rounds, and the key bumped before every round after the first."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        if round_index:
            k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
        product0, product1 = M0 * c0, M1 * c2
        c0, c1, c2, c3 = (product1 >> 32) ^ c1 ^ k0, product1 & MASK, (product0 >> 32) ^ c3 ^ k1, product0 & MASK
    return c0, c1, c2, c3


def blocks_of(codes: np.ndarray) -> list[tuple[tuple[int, ...], tuple[int, int]]]:
    """The counter and key of each pattern: every word an affine map of the pattern, modulo 2^32."""
    maps = ((0x9E3779B9, 0x243F6A88), (0x85EBCA6B, 0x13198A2E), (0xC2B2AE35, 0x03707344), (0x27D4EB2F, 0x165667B1))
    return [
        (
            tuple((int(k) * a + b) & MASK for a, b in maps),
            (((int(k) ^ 0xA4093822) * 0x9E3779B1) & MASK, ((int(k) + 0x299F31D0) * 0x85EBCA77) & MASK),
        )
        for k in codes
    ]


def reference(codes: np.ndarray) -> np.ndarray:
    for counter, key, want in KNOWN_ANSWERS:
        assert philox(counter, key) == want, ("Random123 known answer", counter)
    return np.array([philox(counter, key) for counter, key in blocks_of(codes)], np.float64)
