"""Top-k on fragments: keep the k largest of each row of an 8 by 32 tile and zero the rest

The tile is loaded once and relaid out in the blocked order of a warp, so each lane takes the fragment it holds: eight
elements of one row, and lanes 4r to 4r+3 hold row r. A lane ranks each of its elements against the whole row. It
reads the other 24 elements of the row from its three row mates (lanes ^1, ^2 and ^3) with one `shfl_xor` per register
and mask. An element is kept when fewer than k row elements come before it in the descending order, where an equal value
comes before only from a lower column. Each row therefore keeps exactly k elements, and a tie at the boundary keeps the
lowest columns, which the NumPy oracle matches exactly on the device. The kept values re-enter as a tile of the same
layout for one store. A tile whose size does not fill the warp is refused at capture.

Milestone: 4
Topics: tiles, fragments, warp shuffles, top-k, ties
Needs: 550_tiles_transpose_through_shared_memory, 425_threads_exchange_values_between_warp_lanes
"""

import logging

import numpy as np

import krn
from krn import Blocks, Const, Matrix, kernel, warp
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError, TargetError

log = logging.getLogger("570_tiles_keep_the_top_k_of_each_row")


@kernel
def keep_top_k(a: Matrix[T.i32], out: Matrix[T.i32], k: Const[int]) -> None:
    # Kernels read no module variables, so the tile is 8 rows by 32 columns as literals. A sequence rebound inside a
    # `range` loop is not carried between iterations, so the mates are gathered by looping over the literal tuple.
    tile = a[0:8, 0:32].pad[0, 0](0)
    blocked = tile.relayout("blocked")
    values = blocked.fragment()
    column = warp.lane() & 3  # the lane holds columns 8 * column to 8 * column + 7 of its row
    row = values
    cols = ()
    for e in (0, 1, 2, 3, 4, 5, 6, 7):
        cols = (*cols, 8 * column + e)
    for mask in (1, 2, 3):
        mates = ()
        for v in values:
            mates = (*mates, warp.shfl_xor(v, mask))
        row = (*row, *mates)
        for e in (0, 1, 2, 3, 4, 5, 6, 7):
            cols = (*cols, 8 * (column ^ mask) + e)
    kept = ()
    for e, v in enumerate(values):
        c = 8 * column + e
        ahead = T.i32(0)
        for n, w in enumerate(row):
            before = w > v or (w == v and cols[n] < c)
            ahead = ahead + (T.i32(1) if before else T.i32(0))
        kept = (*kept, v if ahead < k else T.i32(0))
    out[0:8, 0:32] = blocked.from_fragment(kept)


@kernel
def fragment_ragged(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    tile = a[0:8, 0:31].pad[0, 0](0)
    out[0:8, 0:31] = tile.from_fragment(tile.fragment())


def keep(a: np.ndarray, k: int) -> np.ndarray:
    device = krn.device()
    out = np.zeros((8, 32), np.int32)
    keep_top_k[device](a, out, k, launch=Blocks(1, 1, threads=32))
    return out


def oracle(a: np.ndarray, k: int) -> np.ndarray:
    """The first k of each row in descending order, ties taken from the lowest column, and zero elsewhere."""
    order = np.argsort(-a.astype(np.int64), axis=1, kind="stable")[:, :k]
    kept = np.zeros_like(a)
    np.put_along_axis(kept, order, np.take_along_axis(a, order, axis=1), axis=1)
    return kept


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    if (
        device.target.vendor == "cpu"
    ):  # a CPU warp is one lane: the blocked fragment and its shuffles are refused by name
        try:
            capture(keep_top_k, np.zeros((8, 32), np.int32), np.zeros((8, 32), np.int32), 3, target=device.target)
        except TargetError as refusal:
            assert "a CPU warp is one lane" in str(refusal) and 'relayout("blocked")' in str(refusal), str(refusal)
            log.info("%s keep_top_k is refused before any launch: %s", level, refusal.reason)
        else:
            raise AssertionError("the CPU captured a blocked fragment with shuffles")
        return

    a = (np.arange(256, dtype=np.int32) * 37 % 256 - 128).reshape(8, 32)
    kept = keep(a, 3)
    np.testing.assert_array_equal(kept, oracle(a, 3))
    log.info(
        "%s k=3 keeps the three largest of each row: row 0 of %s keeps %s",
        level,
        a[0].tolist(),
        kept[0][kept[0] != 0].tolist(),
    )

    rng = np.random.default_rng(0)  # seed 0
    a = rng.permutation(256).astype(np.int32).reshape(8, 32) - 128
    a[0, :2] = (np.iinfo(np.int32).min, np.iinfo(np.int32).max)
    a[1, :4] = 127
    for k in (1, 2, 3, 32):
        np.testing.assert_array_equal(keep(a, k), oracle(a, k))
    log.info("%s seed 0 with int32 extremes and four tied maxima: k=1, 2, 3 and 32 equal the NumPy oracle", level)

    tied = np.full((8, 32), 7, np.int32)
    want = np.zeros((8, 32), np.int32)
    want[:, :3] = 7
    np.testing.assert_array_equal(keep(tied, 3), want)
    log.info("%s all-equal rows with k=3 keep columns 0 to 2, the lowest columns of the tie", level)

    try:
        capture(fragment_ragged, target=device.target)
    except CaptureError as error:
        assert "to fill the warp's 32 lanes" in str(error), str(error)
    else:
        raise AssertionError("expected CaptureError")
    log.info("%s an 8 by 31 tile is refused: its 248 elements do not fill the warp's 32 lanes", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
