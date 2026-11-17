"""Normalization helpers over blocks of a tile.

`rms`, `l1`, `l2` and `frobenius` are block templates: `x.rms[2, 2]()` gives one norm per 2 by 2 block, as
`x.max[2, 2]()` gives one maximum. For a block the L2 norm of its values is their Frobenius norm, so the two are one
computation under two names. `group_norm`, `instance_norm` and `batch_norm` are device functions for `x.map[2, 2](f)`,
which replaces each block with its normalized values: the group is the whole block, the instance is each row of the
block, and the batch is each column of the block. Each variance is the mean of squares over the same axes, with eps
added inside the root, so a normalized block has zero mean and unit variance along its axes up to eps.
"""

from krn import block_op, kernel, math


@block_op(kind="reduce")
def rms(b):
    return math.sqrt((b * b).mean(axis=0, keepdims=True).mean(axis=1, keepdims=True))


@block_op(kind="reduce")
def l1(b):
    return math.abs(b).sum(axis=0, keepdims=True).sum(axis=1, keepdims=True)


@block_op(kind="reduce")
def l2(b):
    return math.sqrt((b * b).sum(axis=0, keepdims=True).sum(axis=1, keepdims=True))


@block_op(kind="reduce")
def frobenius(b):
    return math.sqrt((b * b).sum(axis=0, keepdims=True).sum(axis=1, keepdims=True))


@kernel
def group_norm(b):
    return (b - b.mean(axis=0, keepdims=True).mean(axis=1, keepdims=True)) / math.sqrt(
        (
            (b - b.mean(axis=0, keepdims=True).mean(axis=1, keepdims=True))
            * (b - b.mean(axis=0, keepdims=True).mean(axis=1, keepdims=True))
        )
        .mean(axis=0, keepdims=True)
        .mean(axis=1, keepdims=True)
        + 1e-5
    )


@kernel
def instance_norm(b):
    return (b - b.mean(axis=1, keepdims=True)) / math.sqrt(
        ((b - b.mean(axis=1, keepdims=True)) * (b - b.mean(axis=1, keepdims=True))).mean(axis=1, keepdims=True) + 1e-5
    )


@kernel
def batch_norm(b):
    return (b - b.mean(axis=0, keepdims=True)) / math.sqrt(
        ((b - b.mean(axis=0, keepdims=True)) * (b - b.mean(axis=0, keepdims=True))).mean(axis=0, keepdims=True) + 1e-5
    )
