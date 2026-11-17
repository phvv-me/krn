"""Norms of each block and normalized blocks, on the card, each checked against NumPy per 2 by 2 block

`x.rms[2, 2]()`, `x.l1[2, 2]()`, `x.l2[2, 2]()` and `x.frobenius[2, 2]()` give one norm per block; the templates
are block_op reductions in `krn.lib.norms`. `x.map[2, 2](group_norm)`, `instance_norm` and `batch_norm` replace each
block with its normalized values: the group is the block, the instance is each row of it, and the batch is each column.
The reference reshapes the 8 by 8 tile into its 2 by 2 blocks and computes each norm and normalization in float64.

Milestone: 4
Topics: block templates, norms, normalization, block_op, map blocks
Needs: 530_tiles_user_block_templates
"""

import logging

import numpy as np

import krn
import krn.lib.norms  # importing the module registers rms, l1, l2 and frobenius as block templates
from krn import Matrix, Tiles, block, kernel
from krn import types as T
from krn.lib.norms import batch_norm, group_norm, instance_norm

log = logging.getLogger("535_tiles_normalization_helpers")


@kernel
def rms_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 4)
    in_rows, in_cols = block.tile(8, 8)
    out[rows, cols] = x[in_rows, in_cols].rms[2, 2]()


@kernel
def l1_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 4)
    in_rows, in_cols = block.tile(8, 8)
    out[rows, cols] = x[in_rows, in_cols].l1[2, 2]()


@kernel
def l2_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 4)
    in_rows, in_cols = block.tile(8, 8)
    out[rows, cols] = x[in_rows, in_cols].l2[2, 2]()


@kernel
def frobenius_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 4)
    in_rows, in_cols = block.tile(8, 8)
    out[rows, cols] = x[in_rows, in_cols].frobenius[2, 2]()


@kernel
def group_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    in_rows, in_cols = block.tile(8, 8)
    out[in_rows, in_cols] = x[in_rows, in_cols].map[2, 2](group_norm)


@kernel
def instance_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    in_rows, in_cols = block.tile(8, 8)
    out[in_rows, in_cols] = x[in_rows, in_cols].map[2, 2](instance_norm)


@kernel
def batch_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    in_rows, in_cols = block.tile(8, 8)
    out[in_rows, in_cols] = x[in_rows, in_cols].map[2, 2](batch_norm)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    rng = np.random.default_rng(13)  # seed 13
    a = rng.standard_normal((8, 8)).astype(np.float32)
    a[0, 1] = np.inf  # a block that holds an infinity: its norms are infinite, as the reference's are
    blocks = a.astype(np.float64).reshape(4, 2, 4, 2).transpose(0, 2, 1, 3)  # (block row, block column, row, column)
    launch = Tiles(a.shape, (8, 8))

    norms = [
        ("rms", rms_blocks, np.sqrt((blocks * blocks).mean(axis=(2, 3)))),
        ("l1", l1_blocks, np.abs(blocks).sum(axis=(2, 3))),
        ("l2", l2_blocks, np.sqrt((blocks * blocks).sum(axis=(2, 3)))),
        ("frobenius", frobenius_blocks, np.sqrt((blocks * blocks).sum(axis=(2, 3)))),
    ]
    for label, run, want in norms:
        out = np.zeros((4, 4), np.float32)
        run[device](a, out, launch=launch)
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=0, err_msg=label)
    log.info("%s rms, l1, l2 and frobenius of the 16 blocks agree with float64 NumPy", level)

    finite = a.copy()
    finite[0, 1] = 0.5  # the normalizations need finite values: an infinity makes a block's mean infinite
    blocks = finite.astype(np.float64).reshape(4, 2, 4, 2).transpose(0, 2, 1, 3)
    mean_all = blocks.mean(axis=(2, 3), keepdims=True)
    group = (blocks - mean_all) / np.sqrt(((blocks - mean_all) ** 2).mean(axis=(2, 3), keepdims=True) + 1e-5)
    mean_row = blocks.mean(axis=3, keepdims=True)
    instance = (blocks - mean_row) / np.sqrt(((blocks - mean_row) ** 2).mean(axis=3, keepdims=True) + 1e-5)
    mean_col = blocks.mean(axis=2, keepdims=True)
    batch = (blocks - mean_col) / np.sqrt(((blocks - mean_col) ** 2).mean(axis=2, keepdims=True) + 1e-5)
    normalizations = [
        ("group", group_blocks, group),
        ("instance", instance_blocks, instance),
        ("batch", batch_blocks, batch),
    ]
    for label, run, want in normalizations:
        out = np.zeros((8, 8), np.float32)
        run[device](finite, out, launch=launch)
        np.testing.assert_allclose(out, want.transpose(0, 2, 1, 3).reshape(8, 8), rtol=1e-4, atol=1e-4, err_msg=label)
    log.info("%s group, instance and batch normalization of the 16 blocks agree with float64 NumPy", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
