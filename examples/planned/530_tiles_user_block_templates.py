"""Register a block template of your own with `@block_op(kind="reduce")`, and check it against the built-in reductions

`range_` is a device function over a block that returns one element per block, shaped (1, 1). Once registered, the name
`x.range_[2, 2]()` applies it to each 2 by 2 block of a tile, as `x.max[2, 2]()` does. Its value is the block's maximum
minus its minimum, which is what `x.max[2, 2]() - x.min[2, 2]()` gives, bit for bit, including blocks that hold an
infinity. A name that a built-in template holds is refused at registration, and the error names both functions.

Milestone: 4
Topics: block templates, user reductions, block_op, collision refusal
Needs: 500_tiles_pool_blocks_with_max_and_mean
"""

import logging

import numpy as np

import krn
from krn import Matrix, Tiles, block, block_op, kernel
from krn import types as T

log = logging.getLogger("530_tiles_user_block_templates")


@block_op(kind="reduce")
def range_(b):
    return b.max(axis=0, keepdims=True).max(axis=1, keepdims=True) - b.min(axis=0, keepdims=True).min(
        axis=1, keepdims=True
    )


@kernel
def check(x: Matrix[T.f32], got: Matrix[T.f32], want: Matrix[T.f32]) -> None:
    rows, cols = block.tile(2, 2)
    in_rows, in_cols = block.tile(4, 4)
    got[rows, cols] = x[in_rows, in_cols].range_[2, 2]()
    want[rows, cols] = x[in_rows, in_cols].max[2, 2]() - x[in_rows, in_cols].min[2, 2]()


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    rng = np.random.default_rng(9)  # seed 9
    a = rng.standard_normal((8, 8)).astype(np.float32)
    a[0, 1] = np.inf  # a block that holds an infinity keeps it in the range
    a[5, 6] = -np.inf
    got, want = np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32)
    check[device](a, got, want, launch=Tiles(a.shape, (4, 4)))
    blocks = a.reshape(4, 2, 4, 2)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got, blocks.max(axis=(1, 3)) - blocks.min(axis=(1, 3)))
    log.info("%s range_ over 16 blocks equals max minus min bit for bit: %s", level, got.ravel()[:4].tolist())

    try:

        @block_op(kind="reduce")
        def max(b):
            return b

    except ValueError as error:
        log.info("%s refused at registration: %s", level, error)
    else:
        raise AssertionError("a name held by a built-in template must be refused")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
