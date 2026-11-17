"""Warp collectives on the card: a butterfly sum, an inclusive scan, a ballot and a vote, checked per warp against NumPy

A warp is the group of lanes that run in lockstep (32 on NVIDIA, 64 on AMD CDNA), and `warp.size()` gives the width at
capture, so the loops are written once: their round count is log2 of that width, not a number typed in.
`warp.shfl_xor(x, m)` reads the value of lane `^ m` (a butterfly), `warp.shfl_up(x, d)` the value of lane `- d` (a
scan), `warp.ballot(p)` collects a bit per lane, and `warp.all(p)` answers for the whole warp. The 384 threads are
three blocks of 128, so each warp is whole, and every warp's result is checked against the lane count the card
reports. The capture also shows the device instruction the card's compiler lowers the shuffle to: NVVM on NVIDIA, AIR
on Apple.

Milestone: 4
Topics: warps, shuffles, ballot, votes, device text
Needs: 420_threads_reduce_a_block_through_shared_memory
"""

import logging

import numpy as np

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.debug import capture, emit

log = logging.getLogger("425_threads_exchange_values_between_warp_lanes")
THREADS = 384
LAUNCH = Blocks(3, threads=128)
NVVM_SHUFFLE_XOR = "llvm.nvvm.shfl.sync.bfly.i32"
AIR_SHUFFLE_XOR = "air.simd_shuffle.i32"  # a mask that is not a literal is printed per lane, as each lane's source lane


@kernel
def rounds(width: int) -> int:
    """The rounds of a butterfly or a scan over `width` lanes: log2 of the width."""
    return width.bit_length() - 1


@kernel
def butterfly_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    total = x[i]
    for step in range(rounds(warp.size())):
        total = total + warp.shfl_xor(total, 1 << step)
    if warp.lane() == 0:
        out[i // warp.size()] = total


@kernel
def inclusive_scan(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    value = x[i]
    for step in range(rounds(warp.size())):
        other = warp.shfl_up(value, 1 << step)
        if warp.lane() >= 1 << step:
            value = value + other
    out[i] = value


@kernel
def votes(x: Vector[T.i32], ballots: Vector[T.u64], unanimous: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    positive = T.u1(x[i] > 0)
    mask = warp.ballot(positive)
    everyone = warp.all(positive)
    if warp.lane() == 0:
        ballots[i // warp.size()] = mask
        unanimous[i // warp.size()] = T.i32(1) if everyone else T.i32(0)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    lanes = device.target.warp_size
    warps = THREADS // lanes
    rng = np.random.default_rng(3)

    text = emit(capture(butterfly_sum, target=device.target), device.target)
    if device.target.vendor == "cpu":  # a one-lane warp has no partner lane: the butterfly has no rounds, so no shuffle
        assert "shfl" not in text and "simd_shuffle" not in text, text
        log.info("[capture] warp.shfl_xor is printed as no shuffle on the one-lane warp")
    else:
        shuffle_xor = AIR_SHUFFLE_XOR if device.target.vendor == "apple" else NVVM_SHUFFLE_XOR
        assert shuffle_xor in text, shuffle_xor
        log.info("[capture] warp.shfl_xor is printed as %s", shuffle_xor)

    x = rng.standard_normal(THREADS).astype(np.float32)
    sums = np.zeros(warps, np.float32)
    butterfly_sum[device](x, sums, launch=LAUNCH)
    np.testing.assert_allclose(sums, x.reshape(warps, lanes).sum(1), atol=1e-5)
    log.info("%s butterfly sum matches numpy per warp of %d lanes", level, lanes)

    counts = rng.integers(0, 5, THREADS).astype(np.int32)
    scanned = np.zeros(THREADS, np.int32)
    inclusive_scan[device](counts, scanned, launch=LAUNCH)
    np.testing.assert_array_equal(scanned, np.cumsum(counts.reshape(warps, lanes), axis=1).reshape(-1))
    log.info("%s inclusive scan matches cumsum per warp", level)

    signs = np.where(np.arange(THREADS) % 4 == 0, 3, -1).astype(np.int32)
    signs[lanes : 2 * lanes] = 7  # the second warp is unanimous
    positive = (signs > 0).reshape(warps, lanes)
    want_ballots = [sum(1 << lane for lane in range(lanes) if row[lane]) for row in positive]
    ballots, unanimous = np.zeros(warps, np.uint64), np.zeros(warps, np.int32)
    votes[device](signs, ballots, unanimous, launch=LAUNCH)
    np.testing.assert_array_equal(ballots, want_ballots)
    np.testing.assert_array_equal(unanimous, positive.all(1).astype(np.int32))
    log.info("%s ballots %s, unanimous %s", level, [hex(int(b)) for b in ballots], unanimous.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
