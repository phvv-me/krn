"""A 32-lane tile exchanges values through shared memory and `tile.sync()`, rotating every tile by one lane a round

The block of 64 threads splits into tiles of 32 lanes, one SIMD group on the Apple GPU and one warp on the cards. Each
round every lane reads its neighbor's value, syncs its tile, writes its own and syncs again, so a lane that reads
before its neighbor writes, or writes before its neighbor reads, leaves a wrong value. On Apple `tile.sync()` is the
SIMD-group barrier, which waits for every lane of the group, so only a tile as wide as the group has one there; a
narrower tile has a partial mask, and its refusal is printed for the Apple target. After 50 rounds every lane holds the
value of the lane 50 places ahead in its tile, which must equal NumPy's rotation of every tile exactly.

Milestone: 4
Topics: tile barriers, SIMD-group barrier, shared memory, named refusal of a partial mask
Needs: 430_threads_reduce_and_scan_with_cooperative_groups
"""

import logging

import numpy as np

import krn
from krn import Blocks, Const, Vector, block, cg, grid, kernel, shared_array, targets, thread
from krn import types as T
from krn.debug import capture, emit
from krn.errors import CaptureError, TargetError

log = logging.getLogger("450_threads_sync_a_simd_group_tile")
THREADS, TILE, ROUNDS = 64, 32, 50
LAUNCH = Blocks(4, threads=THREADS)


@kernel
def rotate_within_tiles(x: Vector[T.u32], out: Vector[T.u32], rounds: Const[int]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), 32)
    scratch = shared_array(T.u32, 64)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    tile.sync()
    for _ in range(rounds):
        neighbor = scratch[t // 32 * 32 + (t + 1) % 32]
        block.sync()
        scratch[t] = neighbor
        tile.sync()
    out[grid.thread_rank()] = scratch[t]


@kernel
def narrow_tile_sync(out: Vector[T.u32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), 8)
    out[grid.thread_rank()] = tile.thread_rank()
    tile.sync()


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(3)
    x = rng.permutation(4 * THREADS).astype(np.uint32)
    out = np.zeros_like(x)
    try:
        rotate_within_tiles[device](x, out, ROUNDS, launch=LAUNCH)
    except CaptureError as refusal:  # a 32-lane tile needs a 32-lane warp, and a CPU warp is one lane
        assert device.target.warp_size == 1 and "target warp size 1" in str(refusal), str(refusal)
        log.info("%s 32-lane tiles are refused before any launch: a CPU warp is one lane", level)
    else:
        want = np.roll(x.reshape(-1, TILE), -ROUNDS, axis=1).reshape(-1)
        np.testing.assert_array_equal(out, want)
        log.info(
            "%s %d rounds of neighbor exchange over 32-lane tiles agree with numpy on %d lanes", level, ROUNDS, x.size
        )

    apple = targets.Apple.of("apple_m4")
    try:
        emit(capture(narrow_tile_sync, np.zeros(THREADS, np.uint32), target=apple), apple)
    except TargetError as error:
        assert error.feature == "warp.sync", error.feature
        assert "every lane of the SIMD group" in error.reason, error.reason
        log.info("[emit] %s refuses the 8-lane tile before any launch: %s", apple.arch, error.instead)
    else:
        raise AssertionError(f"expected TargetError on {apple.arch}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
