"""Signed 8-bit lanes added with saturation, checked lane by lane: `krn.math.saturating_add` on every device, and
the NVIDIA instruction `vaddss4` on the cards that have it

`krn.math.saturating_add` computes the four lanes on every target: the instruction where the target has one, and
otherwise lane by lane, so the Apple GPU runs the emulation. `krn.lang.nv.vaddss4` is one NVIDIA SIMD instruction,
native from sm_80, and no other target has it, so it is refused at capture on Apple, CPU and AMD with a TargetError
that names the feature and `krn.math`. A lane-by-lane oracle built from Python integers checks every lane: a sum
outside -128 to 127 saturates at the limit instead of wrapping. The two edge words come first, then 300 seeded random
words, so the launch crosses a block edge and the random lanes saturate often. The refusals are read here from capture,
which needs no device.

Milestone: 4
Topics: NVIDIA SIMD instructions, saturating lanes, random sweep, target refusal
Needs: 425_threads_exchange_values_between_warp_lanes
"""

import logging

import numpy as np

import krn
from krn import Vector, items, kernel, math, targets
from krn import types as T
from krn.debug import capture
from krn.errors import TargetError
from krn.lang.nv import vaddss4

log = logging.getLogger("435_threads_add_saturating_simd_lanes")
SEED = 0


@kernel
def lanes_add(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = vaddss4(a[i], b[i])


def lanes_oracle(a: int, b: int) -> int:
    result = 0
    for lane in range(4):
        x, y = (a >> (8 * lane)) & 0xFF, (b >> (8 * lane)) & 0xFF
        x, y = x - 256 if x >= 128 else x, y - 256 if y >= 128 else y
        result |= (max(-128, min(127, x + y)) & 0xFF) << (8 * lane)
    return result


@kernel
def lanes_add_general(a: Vector[T.i8x4], b: Vector[T.i8x4], out: Vector[T.i8x4]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.saturating_add(a[i], b[i])


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(SEED)
    a = np.concatenate([np.array([0xFF01807F, 0x7F7F7F7F], np.uint32), rng.integers(0, 2**32, 300, dtype=np.uint32)])
    b = np.concatenate([np.array([0x02FF8001, 0x01010101], np.uint32), rng.integers(0, 2**32, 300, dtype=np.uint32)])
    expected = [lanes_oracle(int(x), int(y)) for x, y in zip(a, b, strict=True)]
    out = np.zeros(a.size, np.uint32)
    lanes_add_general[device](a, b, out)
    assert out[:2].tolist() == [0x0100807F, 0x7F7F7F7F], [hex(v) for v in out[:2]]
    assert out.tolist() == expected
    log.info("%s math.saturating_add on the lanes: 300 random words agree with the lane oracle", level)
    if device.target.vendor == "nv":
        exact = np.zeros_like(out)
        lanes_add[device](a, b, exact)
        assert exact.tolist() == expected
        log.info("%s vaddss4 on the card: agrees with the lane oracle and math.saturating_add", level)

    for target in (targets.CPU.of("avx512"), targets.Apple.of("apple_m4"), targets.AMD.of("gfx942")):
        try:
            capture(lanes_add, target=target)
        except TargetError as error:
            assert error.feature == "krn.lang.nv.vaddss4", error.feature
            assert "one NVIDIA SIMD instruction" in error.reason, error.reason
            assert "krn.math" in error.instead, error.instead
            log.info("[capture] %s refuses vaddss4 before any launch: %s", target.arch, error.instead)
        else:
            raise AssertionError(f"expected TargetError on {target.arch}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
