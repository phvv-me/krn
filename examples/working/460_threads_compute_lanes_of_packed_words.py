"""Seven lane operations on packed words, every lane checked against Python integers: `krn.simd` on every device

A packed word holds four 8-bit lanes or two 16-bit lanes, and `krn.simd` computes all of a word's lanes in one step:
saturating add and subtract, maximum, minimum, distance, average and negation. Each function takes packed words only
and returns one, so a kernel moves whole words. Every target runs the same lane rule, lane by lane; the NVIDIA
instruction behind each function is registered but not selected for these word types yet. The edge words (the most
negative, zero, and the most positive lane in
every position) come first, then 300 seeded random words per type, and every lane of every result equals a Python
integer oracle. A scalar operand and a signed average are refused by name at capture, before any launch.

Milestone: 4
Topics: packed words, SIMD lanes, saturating arithmetic, lane-wise refusal, averages
Needs: 435_threads_add_saturating_simd_lanes
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, debug, items, kernel, simd, targets
from krn import types as T
from krn.debug import capture
from krn.errors import TargetError

REFUSED = debug.from_text(
    """
    from krn import Vector, items, kernel, simd
    from krn import types as T


    @kernel
    def scalar_add(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
        for i in items(a):
            out[i] = simd.saturating_add(a[i], b[i])
    """,
    "refused_packed_lanes",
)

log = logging.getLogger("460_threads_compute_lanes_of_packed_words")
SEED = 0
RANDOM = 300


@kernel
def lanes_i8x4(
    a: Vector[T.i8x4],
    b: Vector[T.i8x4],
    sat_add: Vector[T.i8x4],
    sat_sub: Vector[T.i8x4],
    top: Vector[T.i8x4],
    bottom: Vector[T.i8x4],
    distance: Vector[T.u8x4],
    negation: Vector[T.i8x4],
) -> None:
    for i in items(a):
        sat_add[i] = simd.saturating_add(a[i], b[i])
        sat_sub[i] = simd.saturating_sub(a[i], b[i])
        top[i] = simd.max(a[i], b[i])
        bottom[i] = simd.min(a[i], b[i])
        distance[i] = simd.abs_diff(a[i], b[i])
        negation[i] = simd.neg(a[i])


@kernel
def lanes_u8x4(
    a: Vector[T.u8x4],
    b: Vector[T.u8x4],
    sat_add: Vector[T.u8x4],
    sat_sub: Vector[T.u8x4],
    top: Vector[T.u8x4],
    bottom: Vector[T.u8x4],
    distance: Vector[T.u8x4],
    average: Vector[T.u8x4],
    negation: Vector[T.u8x4],
) -> None:
    for i in items(a):
        sat_add[i] = simd.saturating_add(a[i], b[i])
        sat_sub[i] = simd.saturating_sub(a[i], b[i])
        top[i] = simd.max(a[i], b[i])
        bottom[i] = simd.min(a[i], b[i])
        distance[i] = simd.abs_diff(a[i], b[i])
        average[i] = simd.avg(a[i], b[i])
        negation[i] = simd.neg(a[i])


@kernel
def lanes_i16x2(
    a: Vector[T.i16x2],
    b: Vector[T.i16x2],
    sat_add: Vector[T.i16x2],
    sat_sub: Vector[T.i16x2],
    top: Vector[T.i16x2],
    bottom: Vector[T.i16x2],
    distance: Vector[T.u16x2],
    negation: Vector[T.i16x2],
) -> None:
    for i in items(a):
        sat_add[i] = simd.saturating_add(a[i], b[i])
        sat_sub[i] = simd.saturating_sub(a[i], b[i])
        top[i] = simd.max(a[i], b[i])
        bottom[i] = simd.min(a[i], b[i])
        distance[i] = simd.abs_diff(a[i], b[i])
        negation[i] = simd.neg(a[i])


@kernel
def lanes_u16x2(
    a: Vector[T.u16x2],
    b: Vector[T.u16x2],
    sat_add: Vector[T.u16x2],
    sat_sub: Vector[T.u16x2],
    top: Vector[T.u16x2],
    bottom: Vector[T.u16x2],
    distance: Vector[T.u16x2],
    average: Vector[T.u16x2],
    negation: Vector[T.u16x2],
) -> None:
    for i in items(a):
        sat_add[i] = simd.saturating_add(a[i], b[i])
        sat_sub[i] = simd.saturating_sub(a[i], b[i])
        top[i] = simd.max(a[i], b[i])
        bottom[i] = simd.min(a[i], b[i])
        distance[i] = simd.abs_diff(a[i], b[i])
        average[i] = simd.avg(a[i], b[i])
        negation[i] = simd.neg(a[i])


@kernel
def signed_average(a: Vector[T.i8x4], b: Vector[T.i8x4], out: Vector[T.i8x4]) -> None:
    for i in items(a):
        out[i] = simd.avg(a[i], b[i])


def lanes_of(word: int, bits: int, signed: bool) -> list[int]:
    """The lanes of a word, the first lane lowest, as Python integers of the lane's type."""
    mask = (1 << bits) - 1
    lanes = [(word >> (lane * bits)) & mask for lane in range(32 // bits)]
    return [lane - (1 << bits) if signed and lane >> (bits - 1) else lane for lane in lanes]


def word_of(lanes: list[int], bits: int) -> int:
    """The bit pattern of a word from its lanes, each wrapped to its width."""
    return sum((lane & ((1 << bits) - 1)) << (index * bits) for index, lane in enumerate(lanes))


def oracle(name: str, a: int, b: int, bits: int, signed: bool) -> int:
    """One packed word of `name` over Python integers, lane by lane: the rule of each function, not krn's code."""
    low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    xs, ys = lanes_of(a, bits, signed), lanes_of(b, bits, signed)
    out: list[int] = []
    for x, y in zip(xs, ys, strict=True):
        match name:
            case "saturating_add":
                out.append(min(high, max(low, x + y)))
            case "saturating_sub":
                out.append(min(high, max(low, x - y)))
            case "max":
                out.append(max(x, y))
            case "min":
                out.append(min(x, y))
            case "abs_diff":
                out.append(abs(x - y))
            case "avg":
                out.append((x + y + 1) >> 1)
            case "neg":
                out.append(-x)
            case _:
                raise ValueError(name)
    return word_of(out, bits)


def words_of(rng: np.random.Generator, count: int) -> np.ndarray:
    """Edge words first, then seeded random words: the extremes of each lane in every position."""
    edges = np.array([0x80807F7F, 0x7F7F8080, 0x00000000, 0xFFFFFFFF, 0x80000001, 0x7F0180FF, 0x01FF0080], np.uint32)
    return np.concatenate([edges, rng.integers(0, 2**32, count, dtype=np.uint32)])


def check(name: str, got: np.ndarray, a: np.ndarray, b: np.ndarray, bits: int, signed: bool, device: str) -> None:
    want = np.array([oracle(name, int(x), int(y), bits, signed) for x, y in zip(a, b, strict=True)], np.uint32)
    assert np.array_equal(got, want), (device, name, bits, got[:3].tolist(), want[:3].tolist())


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(SEED)
    a = words_of(rng, RANDOM)
    b = words_of(np.random.default_rng(SEED + 1), RANDOM)
    count = a.size

    out = {name: np.zeros(count, np.uint32) for name in ("add", "sub", "top", "bottom", "distance", "neg")}
    lanes_i8x4(
        a, b, out["add"], out["sub"], out["top"], out["bottom"], out["distance"], out["neg"], launch=Items(count)
    )
    check("saturating_add", out["add"], a, b, 8, True, level)
    check("saturating_sub", out["sub"], a, b, 8, True, level)
    check("max", out["top"], a, b, 8, True, level)
    check("min", out["bottom"], a, b, 8, True, level)
    check("abs_diff", out["distance"], a, b, 8, True, level)
    check("neg", out["neg"], a, np.zeros_like(a), 8, True, level)
    log.info("%s i8x4: saturating add and subtract, max, min, distance and negation agree on %d words", level, count)

    avg = np.zeros(count, np.uint32)
    lanes_u8x4(
        a, b, out["add"], out["sub"], out["top"], out["bottom"], out["distance"], avg, out["neg"], launch=Items(count)
    )
    check("saturating_add", out["add"], a, b, 8, False, level)
    check("saturating_sub", out["sub"], a, b, 8, False, level)
    check("max", out["top"], a, b, 8, False, level)
    check("min", out["bottom"], a, b, 8, False, level)
    check("abs_diff", out["distance"], a, b, 8, False, level)
    check("avg", avg, a, b, 8, False, level)
    check("neg", out["neg"], a, np.zeros_like(a), 8, False, level)
    log.info("%s u8x4: the seven functions agree on %d words, the average rounds up", level, count)

    out16 = {name: np.zeros(count, np.uint32) for name in ("add", "sub", "top", "bottom", "distance", "neg")}
    lanes_i16x2(
        a,
        b,
        out16["add"],
        out16["sub"],
        out16["top"],
        out16["bottom"],
        out16["distance"],
        out16["neg"],
        launch=Items(count),
    )
    check("saturating_add", out16["add"], a, b, 16, True, level)
    check("saturating_sub", out16["sub"], a, b, 16, True, level)
    check("max", out16["top"], a, b, 16, True, level)
    check("min", out16["bottom"], a, b, 16, True, level)
    check("abs_diff", out16["distance"], a, b, 16, True, level)
    check("neg", out16["neg"], a, np.zeros_like(a), 16, True, level)
    log.info("%s i16x2: the six signed functions agree on %d words", level, count)

    avg16 = np.zeros(count, np.uint32)
    lanes_u16x2(
        a,
        b,
        out16["add"],
        out16["sub"],
        out16["top"],
        out16["bottom"],
        out16["distance"],
        avg16,
        out16["neg"],
        launch=Items(count),
    )
    check("saturating_add", out16["add"], a, b, 16, False, level)
    check("saturating_sub", out16["sub"], a, b, 16, False, level)
    check("max", out16["top"], a, b, 16, False, level)
    check("min", out16["bottom"], a, b, 16, False, level)
    check("abs_diff", out16["distance"], a, b, 16, False, level)
    check("avg", avg16, a, b, 16, False, level)
    check("neg", out16["neg"], a, np.zeros_like(a), 16, False, level)
    log.info("%s u16x2: the seven functions agree on %d words", level, count)

    for other in (targets.CPU.of("avx512"), targets.Apple.of("apple_m4"), targets.NV.of("sm_120a")):
        try:
            capture(
                REFUSED.scalar_add, np.zeros(4, np.uint32), np.zeros(4, np.uint32), np.zeros(4, np.uint32), target=other
            )
        except TargetError as error:
            assert "krn.math" in error.instead, error.instead
            log.info("[capture] %s refuses the scalar operand of simd.saturating_add: %s", other.arch, error.instead)
        else:
            raise AssertionError(f"expected a scalar refusal on {other.arch}")
    try:
        capture(
            signed_average,
            np.zeros(4, np.uint32),
            np.zeros(4, np.uint32),
            np.zeros(4, np.uint32),
            target=targets.NV.of("sm_120a"),
        )
    except TargetError as error:
        assert "rounds ties" in error.reason, error.reason
        log.info("[capture] sm_120a refuses the signed average before any launch: %s", error.reason)
    else:
        raise AssertionError("expected a signed-average refusal")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
