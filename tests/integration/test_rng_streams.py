import numpy as np

import krn
from krn import Items, Matrix, Vector, items, kernel, rng
from krn import types as T


@kernel
def counters(first: Vector[T.u64], words: Matrix[T.u64], out: Matrix[T.u64]) -> None:
    for i in items(first):
        a, b, c, d = rng.threefry4x64_20(
            first[i], words[i, 1], words[i, 2], words[i, 3], words[i, 4], words[i, 5], words[i, 6], words[i, 7]
        )
        out[i, 0] = a
        out[i, 1] = b
        out[i, 2] = c
        out[i, 3] = d


def test_threefry4x64_published_blocks() -> None:
    # DEShawResearch/random123 tests/kat_vectors, including non-symmetric counter and key.
    mask = (1 << 64) - 1
    words = np.array(
        [
            [0] * 8,
            [mask] * 8,
            [
                0x243F6A8885A308D3,
                0x13198A2E03707344,
                0xA4093822299F31D0,
                0x082EFA98EC4E6C89,
                0x452821E638D01377,
                0xBE5466CF34E90C6C,
                0xBE5466CF34E90C6C,
                0xC0AC29B7C97C50DD,
            ],
        ],
        dtype=np.uint64,
    )
    expected = np.array(
        [
            [0x09218EBDE6C85537, 0x55941F5266D86105, 0x4BD25E16282434DC, 0xEE29EC846BD2E40B],
            [0x29C24097942BBA1B, 0x0371BBFB0F6F4E11, 0x3C231FFA33F83A1C, 0xCD29113FDE32D168],
            [0xA7E8FDE591651BD9, 0xBAAFD0C30138319B, 0x84A5C1A729E685B9, 0x901D406CCEBC1BA4],
        ],
        dtype=np.uint64,
    )
    for device in krn.devices():
        with device:
            out = np.zeros_like(expected)
            counters(words[:, 0].copy(), words, out, launch=Items(len(words)))
            np.testing.assert_array_equal(out, expected)


@kernel
def streams(first: Vector[T.u64], out: Matrix[T.u64]) -> None:
    for i in items(first):
        a = first[i]
        b, c, d = a + 1, a + 2, a + 3
        x, y, w = a, b, a
        for j in range(10):
            a, b, c, d, word_xoshiro = rng.xoshiro256starstar(a, b, c, d)
            x, y, word_xoroshiro = rng.xoroshiro128plusplus(x, y)
            w, word_wyrand = rng.wyrand(w)
            out[i, j] = word_xoshiro
            out[i, j + 10] = word_xoroshiro
            out[i, j + 20] = word_wyrand


def test_sequential_streams_chain_the_returned_state() -> None:
    # The first two streams are the authors' reference outputs published in rand_xoshiro.
    xoshiro = [
        11520,
        0,
        1509978240,
        1215971899390074240,
        1216172134540287360,
        607988272756665600,
        16172922978634559625,
        8476171486693032832,
        10595114339597558777,
        2904607092377533576,
    ]
    xoroshiro = [
        393217,
        669327710093319,
        1732421326133921491,
        11394790081659126983,
        9555452776773192676,
        3586421180005889563,
        1691397964866707553,
        10735626796753111697,
        15216282715349408991,
        14247243556711267923,
    ]
    mask = (1 << 64) - 1
    state = 1
    wyrand = []
    for _ in range(10):
        state = (state + 0x2D358DCCAA6C78A5) & mask
        product = state * (state ^ 0x8BB84B93962EACC9)
        wyrand.append(((product >> 64) ^ product) & mask)
    expected = np.array([xoshiro + xoroshiro + wyrand], dtype=np.uint64)
    for device in krn.devices():
        with device:
            out = np.zeros_like(expected)
            streams(np.ones(1, np.uint64), out, launch=Items(1))
            np.testing.assert_array_equal(out, expected)
