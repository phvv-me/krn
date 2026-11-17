"""Bit tricks on 32-bit words, checked against Python ints: popcount, leading zeros, lowest set bit and bit reversal

`popc` counts the set bits, `clz` the zero bits above the highest set one (32 for a zero word), `ffs` the position of
the lowest set bit counting from 1 (0 for a zero word), and `brev` reads the 32 bits backwards. Every device runs them,
and each result must equal the same operation on a Python int, bit for bit. The NVIDIA packed add `vaddss4` (four
signed 8-bit lanes with saturation) is a vendor form in `krn.lang.nv`: the NVIDIA devices run it and check each lane,
and every other device refuses it by name before a value is returned.

Milestone: 4
Topics: bit operations, population count, leading zeros, lowest set bit, bit reversal, vendor forms, named refusals
Needs: 435_threads_add_saturating_simd_lanes
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.lang import nv

log = logging.getLogger("485_threads_count_and_locate_bits")


@kernel
def bit_tricks(
    x: Vector[T.u32], count: Vector[T.u32], lead: Vector[T.u32], low: Vector[T.u32], flip: Vector[T.u32]
) -> None:
    for i in items(x.shape[0]):
        count[i] = math.popc(x[i])
        lead[i] = math.clz(x[i])
        low[i] = math.ffs(x[i])
        flip[i] = math.brev(x[i])


@kernel
def add_saturating_lanes(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = nv.vaddss4(a[i], b[i])


def expected_bits(word: int) -> tuple[int, int, int, int]:
    """popc, clz, ffs and brev of one 32-bit word, computed on Python ints."""
    return (
        bin(word).count("1"),
        32 - word.bit_length(),
        (word & -word).bit_length(),
        int(f"{word:032b}"[::-1], 2),
    )


def expected_saturating_sum(a: int, b: int) -> int:
    """Four signed 8-bit lanes added with saturation, lane by lane."""
    out = 0
    for lane in range(4):
        x = (a >> (8 * lane)) & 0xFF
        y = (b >> (8 * lane)) & 0xFF
        x = x - 256 if x >= 128 else x
        y = y - 256 if y >= 128 else y
        out |= (max(-128, min(127, x + y)) & 0xFF) << (8 * lane)
    return out


def main() -> None:
    rng = np.random.default_rng(485)
    words = rng.integers(0, 2**32, 64, dtype=np.uint64).astype(np.uint32)
    words[:4] = [0, 1, 0x80000000, 0xFFFFFFFF]  # zero, lowest bit, highest bit, all ones
    want = [expected_bits(int(word)) for word in words]
    a = rng.integers(0, 2**32, words.size, dtype=np.uint64).astype(np.uint32)
    b = rng.integers(0, 2**32, words.size, dtype=np.uint64).astype(np.uint32)
    for device in krn.devices():
        arch = device.target.arch
        count, lead, low, flip = (np.zeros_like(words) for _ in range(4))
        bit_tricks[device](words, count, lead, low, flip, launch=Items(words.size))
        got = list(zip(count.tolist(), lead.tolist(), low.tolist(), flip.tolist(), strict=True))
        disagreeing = sum(g != w for g, w in zip(got, want, strict=True))
        assert got == want, f"{arch}: bit tricks disagree with Python ints on {disagreeing} words"
        log.info("[device %s] popc, clz, ffs and brev of %d words equal the Python ints", arch, words.size)
        try:
            out = np.zeros_like(a)
            add_saturating_lanes[device](a, b, out, launch=Items(a.size))
        except TargetError as refusal:
            assert "nv.vaddss4" in str(refusal) or "vaddss4" in str(refusal), f"{arch}: refused without naming vaddss4"
            log.info("[device %s] vaddss4 refused by name: %s", arch, str(refusal).splitlines()[0])
            continue
        lanes = [expected_saturating_sum(int(x), int(y)) for x, y in zip(a, b, strict=True)]
        assert out.tolist() == lanes, f"{arch}: vaddss4 disagrees with the lane-by-lane saturating sum"
        log.info("[device %s] vaddss4 on %d pairs of packed words equals the lane-by-lane saturating sum", arch, a.size)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
