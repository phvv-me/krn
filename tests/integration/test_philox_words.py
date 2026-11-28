"""Philox-4x32-10 of `krn.rng.philox4x32` on every device `krn.devices()` lists, all four words, against a
Python-integer oracle written from the Random123 definition (Salmon, Moraes, Dror and Shaw, "Parallel Random
Numbers: As Easy as 1, 2, 3", SC11): each round multiplies counter words 0 and 2 by 0xD2511F53 and 0xCD9E8D57, keeps
the high words, xors them with the other counter word and a key word, and keeps the low words; the key steps by
0x9E3779B9 and 0xBB67AE85 before every round after the first. The three Random123 known-answer blocks (its
tests/kat_vectors at 10 rounds, as JAX's random_impl_test.py quotes them) are checked first, then 2000 seeded blocks.
A second launch reproduces every word, a new key changes every word, and a counter of another width is refused by
name."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, rng
from krn import types as T
from krn.errors import TargetError
from krn.runtime.host import Device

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


def philox_oracle(counter: tuple[int, ...], key: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Philox-4x32-10 in Python integers: ten rounds, and the key bumped before every round after the first."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        if round_index:
            k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
        product0, product1 = M0 * c0, M1 * c2
        c0, c1, c2, c3 = (product1 >> 32) ^ c1 ^ k0, product1 & MASK, (product0 >> 32) ^ c3 ^ k1, product0 & MASK
    return c0, c1, c2, c3


@kernel
def philox_words(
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


@kernel
def philox_wide(c0: Vector[T.u64], out: Vector[T.u32]) -> None:
    for i in items(c0.shape[0]):
        out[i] = rng.philox4x32(c0[i], c0[i], c0[i], c0[i], c0[i], c0[i], 0)


def draw_blocks(device: Device, counters: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """The four words of each block, shape (blocks, 4), drawn on `device` by one thread per block."""
    columns = [np.ascontiguousarray(counters[:, j]) for j in range(4)]
    key_columns = [np.ascontiguousarray(keys[:, j]) for j in range(2)]
    words = [np.zeros(counters.shape[0], np.uint32) for _ in range(4)]
    philox_words[device](*columns, *key_columns, *words, launch=Items(counters.shape[0]))
    return np.stack(words, axis=1)


def seeded_blocks(seed: int, blocks: int) -> tuple[np.ndarray, np.ndarray]:
    rng_seed = np.random.default_rng(seed)
    return rng_seed.integers(0, 2**32, (blocks, 4), dtype=np.uint32), rng_seed.integers(
        0, 2**32, (blocks, 2), dtype=np.uint32
    )


def test_the_oracle_reproduces_the_published_known_answer_blocks() -> None:
    for counter, key, answer in KNOWN_ANSWERS:
        assert philox_oracle(counter, key) == answer, (counter, key)


def test_the_known_answer_blocks_match_on_every_device() -> None:
    counters = np.array([c for c, _, _ in KNOWN_ANSWERS], np.uint32)
    keys = np.array([k for _, k, _ in KNOWN_ANSWERS], np.uint32)
    want = np.array([answer for _, _, answer in KNOWN_ANSWERS], np.uint32)
    for device in krn.devices():
        assert np.array_equal(draw_blocks(device, counters, keys), want), device.target.arch


def test_seeded_blocks_match_the_oracle_in_all_four_words_on_every_device() -> None:
    counters, keys = seeded_blocks(5, 2000)
    want = np.array(
        [philox_oracle(tuple(map(int, c)), tuple(map(int, k))) for c, k in zip(counters, keys, strict=True)], np.uint32
    )
    for device in krn.devices():
        assert np.array_equal(draw_blocks(device, counters, keys), want), device.target.arch


def test_a_second_launch_reproduces_every_word_and_a_new_key_changes_every_word_on_every_device() -> None:
    counters, keys = seeded_blocks(7, 512)
    changed = keys.copy()
    changed[:, 0] ^= np.uint32(1)
    for device in krn.devices():
        first = draw_blocks(device, counters, keys)
        assert np.array_equal(draw_blocks(device, counters, keys), first), device.target.arch
        assert not np.any(draw_blocks(device, counters, changed) == first), device.target.arch


def test_a_counter_of_another_width_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        values = krn.tensor(np.arange(4, dtype=np.uint64), device=device)
        out = krn.empty(4, dtype=T.u32, device=device)
        with pytest.raises(TargetError, match="philox4x32 works on u32 words"):
            philox_wide[device](values, out, launch=Items(4))
