"""
A row run alone and the same row inside a batch give identical bits for the operations that promise it, and nothing for
those that do not

The elementwise scale and the row maximum promise batch and tiling invariance: row 3 of an 8-row batch has the same bits
as the same row run alone, and a row tiled 16 lanes wide has the same bits as one tiled 32 wide, since neither depends
on the launch geometry. The comparison is on the float32 bit patterns, so a -0.0 and a +0.0 would differ, and the rows
are 11 long so every launch is ragged. A row sum keeps no invariance on any target, so asking for one is refused by name
before the launch. The check is only worth its name if it can fail: the maximum of the row without its last element
differs from the full maximum when the last element is the largest.

Milestone: 2
Topics: batch invariance, tiling invariance, bit comparison, invariance refusals
Needs: 215_numerics_request_reproducible_sums
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Invariance, Tiles, block, configure, kernel, zeros
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("227_numerics_one_row_alone_and_inside_a_batch_agree")
SEED = 0
COLS = 11


@kernel
def scale_rows(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols] * 2.0 + 1.0


@kernel
def row_max_16(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].max(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_max_32(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 32)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].max(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def scale_tiles_8_by_16(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(8, 16)
    out[rows, cols] = x[rows, cols] * 2.0 + 1.0


@kernel
def scale_tiles_4_by_32(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4, 32)
    out[rows, cols] = x[rows, cols] * 2.0 + 1.0


@kernel
def row_sum(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def bits(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, np.float32).view(np.uint32)


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise TargetError whose message holds `fragment`, before anything is written."""
    try:
        launch()
    except TargetError as error:
        assert fragment in str(error), str(error)
        log.info("%s %s refused before the launch: %s", level, name, fragment)
    else:
        raise AssertionError(f"expected TargetError for {name}")


def main() -> None:
    rng = np.random.default_rng(SEED)
    batch = rng.normal(size=(8, COLS)).astype(np.float32)
    alone = batch[3:4].copy()
    for device in krn.devices():
        check(device, batch, alone)


def check(device: krn.host.Device, batch: np.ndarray, alone: np.ndarray) -> None:
    level = f"[device {device.target.arch}]"
    alone_scaled = np.zeros_like(alone)
    batch_scaled = np.zeros_like(batch)
    scale_rows[device](alone, alone_scaled)
    scale_rows[device](batch, batch_scaled)
    np.testing.assert_array_equal(bits(alone_scaled[0]), bits(batch_scaled[3]))
    log.info("%s the elementwise row alone and in an 8-row batch agree bit for bit", level)

    alone_max = np.zeros((1, 1), np.float32)
    batch_max = np.zeros((8, 1), np.float32)
    row_max_16[device](alone, alone_max)
    row_max_16[device](batch, batch_max)
    np.testing.assert_array_equal(bits(alone_max), bits(batch_max[3:4]))
    log.info("%s the row maximum alone and in the batch agree: %s", level, alone_max.ravel().tolist())

    wide_max = np.zeros((8, 1), np.float32)
    row_max_32[device](batch, wide_max)
    np.testing.assert_array_equal(bits(batch_max), bits(wide_max))
    log.info("%s the maximum tiled 16 wide and 32 wide agree bit for bit", level)

    x = np.arange(16 * 32, dtype=np.float32).reshape(16, 32) / 7.0
    by_16 = np.zeros_like(x)
    by_32 = np.zeros_like(x)
    scale_tiles_8_by_16[device](x, by_16, launch=Tiles(x.shape, (8, 16)))
    scale_tiles_4_by_32[device](x, by_32, launch=Tiles(x.shape, (4, 32)))
    np.testing.assert_array_equal(bits(by_16), bits(by_32))
    log.info("%s the elementwise scale tiled 8 by 16 and 4 by 32 agree bit for bit", level)

    last_largest = np.array([[1.0, 2.0, 3.0, 9.0]], np.float32)
    full, cut = np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32)
    row_max_16[device](last_largest, full)
    row_max_16[device](np.ascontiguousarray(last_largest[:, :3]), cut)
    assert full[0, 0] == 9.0 and cut[0, 0] == 3.0, (full, cut)
    log.info(
        "%s the row cut to 3 lanes has maximum %s, not %s: a different length is a different problem",
        level,
        cut[0, 0],
        full[0, 0],
    )

    out = np.zeros((8, 1), np.float32)
    with configure(invariance=Invariance.BATCH):
        refused(level, "a batch-invariant row sum", "keeps no invariance", lambda: row_sum[device](batch, out))
    with configure(invariance=Invariance.TILING):
        refused(level, "a tiling-invariant row sum", "keeps no invariance", lambda: row_sum[device](batch, out))
    assert not out.any(), "a refused sum wrote its output"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
