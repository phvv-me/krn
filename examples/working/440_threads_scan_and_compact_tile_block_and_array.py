"""Scan and compaction on the card: prefix sums over a tile, a block and an array, then a stable compaction

A scan replaces each value with the sum of the values before it (exclusive) or up to it (inclusive). The scope decides
who takes part. A tile is a segment of lanes of one warp, so its scan restarts at every segment. A block is every
thread of the block, so one scan covers all of it, whatever its size: a block of six lanes scans as well as one of 32.
An array longer than one block is scanned in three launches: each block scans its own part and writes its total, the
totals are scanned, and each block adds the total of the blocks before it. `scan_long` runs that for a width of 32
lanes and a width of 6 over 301 values, so the last block of each is ragged: 10 blocks of 32 leave 13 valid lanes in
the last, and 51 groups of 6 leave one. Compaction gives each selected value the slot that the exclusive scan of the
mask assigns it, so the selected values keep their order. A block collective that some lanes skip is undefined on a
GPU, so the compiler refuses it at emit, before any launch; that refusal is shown for the card's own target.

Milestone: 5
Topics: scans, compaction, tiles, blocks, groups of any width, ragged arrays, refusals
Needs: 430_threads_reduce_and_scan_with_cooperative_groups
"""

import logging
from pathlib import Path

import numpy as np

import krn
from krn import Blocks, Vector, cg, grid, host, kernel
from krn import types as T
from krn.debug import capture, emit
from krn.errors import CaptureError

log = logging.getLogger("440_threads_scan_and_compact_tile_block_and_array")
THIS = Path(__file__).resolve()
ONE_WARP = Blocks(1, threads=32)
N = 301


@kernel
def tile_scan(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), 2)
    i = grid.thread_rank()
    scan = tile.inclusive_scan(x[i] if i < x.shape[0] else T.i32(0), cg.plus)  # every lane takes part
    if i < x.shape[0]:
        out[i] = scan


@kernel
def block_scan(x: Vector[T.i32], inclusive: Vector[T.i32], exclusive: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    value = T.i32(0)
    if i < x.shape[0]:
        value = x[i]
    scan = group.inclusive_scan(value, cg.plus)
    before = group.exclusive_scan(value, cg.plus, T.i32(0))
    if i < x.shape[0]:
        inclusive[i] = scan
        exclusive[i] = before


@kernel
def scan_groups(x: Vector[T.i32], out: Vector[T.i32], totals: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    value = T.i32(0)
    if i < x.shape[0]:
        value = x[i]
    scan = group.inclusive_scan(value, cg.plus)
    if i < x.shape[0]:
        out[i] = scan
    if group.thread_rank() == group.size() - 1:
        totals[grid.block_rank()] = scan


@kernel
def add_offsets(out: Vector[T.i32], offsets: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    block = grid.block_rank()
    if i < out.shape[0] and block > 0:
        out[i] = out[i] + offsets[block - 1]


@kernel
def compact(x: Vector[T.i32], keep: Vector[T.u1], out: Vector[T.i32], count: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    chosen = i < x.shape[0] and keep[i]
    flag = T.i32(0)
    if chosen:
        flag = T.i32(1)
    slot = group.exclusive_scan(flag, cg.plus, T.i32(0))
    if chosen:
        out[slot] = x[i]
    if i == x.shape[0] - 1:
        count[0] = slot + flag


@kernel
def unmatched_scan(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = group.inclusive_scan(x[i], cg.plus)


def scan_long(device: host.Device, values: np.ndarray, width: int) -> np.ndarray:
    groups = -(-values.size // width)
    scanned, totals = np.zeros_like(values), np.zeros(groups, np.int32)
    scan_groups[device](values, scanned, totals, launch=Blocks(groups, threads=width))
    offsets, spare = np.zeros(groups, np.int32), np.zeros(1, np.int32)
    scan_groups[device](totals, offsets, spare, launch=Blocks(1, threads=groups))
    add_offsets[device](scanned, offsets, launch=Blocks(groups, threads=width))
    return scanned


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    values = np.array([3, 1, 4, 1], np.int32)
    keep = np.array([True, False, True, True])

    pairs = np.zeros(4, np.int32)
    try:
        tile_scan[device](values, pairs, launch=ONE_WARP)
    except CaptureError as refusal:  # a tile of two lanes needs a warp of two, and a CPU warp is one lane
        assert device.target.warp_size == 1 and "target warp size 1" in str(refusal), str(refusal)
        log.info("%s tiles of two are refused before any launch: a CPU warp is one lane", level)
    else:
        np.testing.assert_array_equal(pairs, [3, 4, 4, 5])
        log.info("%s tiles of two restart at each pair: %s", level, pairs.tolist())

    inclusive, exclusive = np.zeros(4, np.int32), np.zeros(4, np.int32)
    block_scan[device](values, inclusive, exclusive, launch=ONE_WARP)
    np.testing.assert_array_equal(inclusive, [3, 4, 8, 9])
    np.testing.assert_array_equal(exclusive, [0, 3, 4, 8])
    log.info("%s block scan: inclusive %s, exclusive %s", level, inclusive.tolist(), exclusive.tolist())

    long = np.arange(1, N + 1, dtype=np.int32)
    for width in (32, 6):
        np.testing.assert_array_equal(scan_long(device, long, width), np.cumsum(long))
        log.info("%s %d values in groups of %d (%d groups) match numpy.cumsum", level, N, width, -(-N // width))

    packed, count = np.zeros(4, np.int32), np.zeros(1, np.int32)
    compact[device](values, keep, packed, count, launch=ONE_WARP)
    np.testing.assert_array_equal(packed[: count[0]], [3, 4, 1])
    log.info("%s stable compaction: %s", level, packed[: count[0]].tolist())

    try:
        emit(capture(unmatched_scan, target=device.target), device.target)
    except CaptureError as refusal:
        first = str(refusal).splitlines()[0].replace(f"{THIS.parent}/", "")
        assert "every thread of its group must reach" in str(refusal)
        log.info("[capture] lanes past the end skip a block collective, refused at emit: %s", first)
    else:
        raise AssertionError("the block collective that some lanes skip was not refused")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
