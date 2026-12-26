"""Launch blocks along the axes a kernel uses: `Tiles((5, 6), (4, 8))` gives two block rows, so a kernel must tile rows
along y with `rows, cols = block.tile(4, 8)`. A kernel that tiles only one axis, with `block.tile(4)`, launched over two
block rows would give every row block the same rows, so the launch refuses it by name. A kernel that reads its block row
with `block.index().y` runs one block per row.

Milestone: 1
Topics: launch geometry, block tiles, block indices, named refusals
Needs: 120_language_mutate_arrays_and_tiles_with_stores
"""

import logging

import numpy as np

import krn
from krn import Blocks, T, Tiles, block, kernel

log = logging.getLogger("176_language_launch_blocks_along_the_axes_a_kernel_uses")


@kernel
def tile_copy(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = x[rows, cols]


@kernel
def x_only_copy(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 8)
    out[rows, cols] = x[rows, cols]


@kernel
def row_of_block(x: T.vf32, out: T.vf32) -> None:
    row = block.index().y
    out[row] = x[row]


def main() -> None:
    values = np.arange(1, 31, dtype=np.float32).reshape(5, 6)
    chunks = np.arange(1, 6, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros((5, 6), np.float32)
            tile_copy(values, out, launch=Tiles(out.shape, (4, 8)))
            np.testing.assert_array_equal(out, values, err_msg=str(device))
            log.info("[device %s] a kernel that tiles both axes copies the ragged matrix", device.target.arch)
            try:
                x_only_copy(values, np.zeros((5, 6), np.float32), launch=Tiles((5, 6), (4, 8)))
            except ValueError as error:
                reason = str(error).split(": ", 1)[-1][:80]
                log.info(
                    "[device %s] a kernel that tiles only x is refused over two block rows: %s",
                    device.target.arch,
                    reason,
                )
            else:
                raise AssertionError(f"{device.target.arch}: the x-only launch over two block rows was not refused")
            out_rows = np.zeros(5, np.float32)
            row_of_block(chunks, out_rows, launch=Blocks(1, 5, threads=1))
            np.testing.assert_array_equal(out_rows, chunks, err_msg=str(device))
            log.info("[device %s] a kernel that reads its block row runs one block per row", device.target.arch)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
