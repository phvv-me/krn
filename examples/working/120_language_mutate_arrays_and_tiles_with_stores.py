"""Array and tile mutation: a separate output leaves x unchanged, and only an explicit tile store changes x

The first kernel writes a separate output and leaves its input alone. The second updates a named tile and stores it
back, so the store is what changes the array. The NumPy arrays are copied to the card, and the written ones are copied
back before each call returns, so the host sees each result without a sync. The source is 300 by 6 and every tile
covers the first four columns only, so the last two columns must come back exactly as they went in.

Milestone: 1
Topics: square root, tiles, copies, mutation
Needs: 110_language_write_gelu_with_a_bias_in_tile_style
"""

import logging

import numpy as np

import krn
from krn import block, kernel
from krn import types as T

log = logging.getLogger("120_language_mutate_arrays_and_tiles_with_stores")


@kernel
def square_root(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1), slice(0, 4)
    out[rows, cols] = x[rows, cols].sqrt()


@kernel
def square_root_inplace(x: T.mf32) -> None:
    rows, cols = block.tile(1), slice(0, 4)
    tile = x[rows, cols]
    tile.sqrt_()
    x[rows, cols] = tile


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    source = np.arange(300 * 6, dtype=np.float32).reshape(300, 6)
    original = source.copy()

    out = np.zeros_like(source)
    square_root[device](source, out)
    np.testing.assert_array_equal(out[:, :4], np.sqrt(source[:, :4]))
    np.testing.assert_array_equal(out[:, 4:], 0)
    np.testing.assert_array_equal(source, original)
    log.info("%s out[0]=%s; x unchanged", level, out[0].tolist())

    square_root_inplace[device](source)
    np.testing.assert_array_equal(source[:, :4], np.sqrt(original[:, :4]))
    np.testing.assert_array_equal(source[:, 4:], original[:, 4:])
    log.info("%s x[0]=%s; the explicit tile store changed the first four columns only", level, source[0].tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
