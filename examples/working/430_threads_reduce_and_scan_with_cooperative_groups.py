"""Cooperative groups on the card: tile sums and a block scan with the collectives of a group, over ragged input

`cg.this_thread_block()` is the group of the block and `cg.tiled_partition(group, 8)` splits it into tiles of eight
lanes. A group has the collectives of CUDA's cooperative groups, such as `reduce(value, cg.plus)` and
`inclusive_scan(value, cg.plus)`, so the kernel never spells a shuffle or a barrier. The 300 values fill five blocks
of 64 threads, so the last block is partly empty: its lanes past the end contribute the identity 0 and write nothing,
and every result is checked against NumPy.

Milestone: 4
Topics: cooperative groups, reductions, scans, ragged input
Needs: 425_threads_exchange_values_between_warp_lanes
"""

import logging

import numpy as np

import krn
from krn import Blocks, Vector, cg, grid, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("430_threads_reduce_and_scan_with_cooperative_groups")
LAUNCH = Blocks(5, threads=64)


@kernel
def tile_sums(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), 8)
    i = grid.thread_rank()
    total = tile.reduce(x[i] if i < x.shape[0] else T.i32(0), cg.plus)
    if i < x.shape[0]:
        out[i] = total


@kernel
def block_scan(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    scan = group.inclusive_scan(x[i] if i < x.shape[0] else T.i32(0), cg.plus)
    if i < x.shape[0]:
        out[i] = scan


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    values = (np.arange(300) % 7).astype(np.int32)
    padded = np.zeros(320, np.int32)
    padded[: values.size] = values
    out = np.zeros_like(values)
    try:
        tile_sums[device](values, out, launch=LAUNCH)
    except CaptureError as refusal:  # a tile larger than the warp needs shared memory, and a CPU warp is one lane
        assert device.target.warp_size == 1 and "target warp size 1" in str(refusal), str(refusal)
        log.info("%s tiles of eight lanes are refused before any launch: a CPU warp is one lane", level)
    else:
        np.testing.assert_array_equal(out, np.repeat(padded.reshape(-1, 8).sum(1), 8)[: values.size])
        log.info("%s tile sums over eight lanes match NumPy on %d values", level, values.size)

    out = np.zeros_like(values)
    block_scan[device](values, out, launch=LAUNCH)
    np.testing.assert_array_equal(out, np.cumsum(padded.reshape(5, 64), axis=1).reshape(-1)[: values.size])
    log.info("%s block scans over 64 threads match NumPy", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
