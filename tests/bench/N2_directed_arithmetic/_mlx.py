"""Feature folder N2 (directed) in MLX: the sum and product of float32 pairs rounded down, up and toward zero. MLX has
no directed rounding: the nearest result moves one step on its float32 word toward the named side wherever its exact
error (TwoSum, Dekker's TwoProduct) points there. Not compiled: the fused kernel loses an exact zero sum's sign."""

import mlx.core as mx
import numpy as np
from kbench import setup

SMALLEST_NEGATIVE = -0x7FFFFFFF  # the int32 word of the negative float32 next to zero


def _toward(nearest: mx.array, up: bool) -> mx.array:
    """The float32 one step from `nearest` toward plus or minus infinity, moved on its word."""
    word = nearest.view(mx.int32)
    outward = (word >= 0) == up  # a step away from zero moves the word away from zero
    moved = mx.where(outward, word + 1, word - 1)
    return mx.where(nearest == 0, 1 if up else SMALLEST_NEGATIVE, moved).astype(mx.int32).view(mx.float32)


def _directions(nearest: mx.array, error: mx.array) -> list[mx.array]:
    down = mx.where(error < 0, _toward(nearest, up=False), nearest)
    up = mx.where(error > 0, _toward(nearest, up=True), nearest)
    return [down, up, mx.where(nearest > 0, down, up)]


def _split(x: mx.array) -> tuple[mx.array, mx.array]:
    high = ((x.view(mx.int32) + 0x800) & -0x1000).view(mx.float32)
    return high, x - high


def directed(a: mx.array, b: mx.array) -> mx.array:
    total = a + b
    virtual = total - a
    total_error = (a - (total - virtual)) + (b - virtual)
    product = a * b
    (a_high, a_low), (b_high, b_low) = _split(a), _split(b)
    product_error = (((a_high * b_high - product) + a_high * b_low) + a_low * b_high) + a_low * b_low
    sums = _directions(total, total_error)
    negative = ((a.view(mx.uint32) | b.view(mx.uint32)) >> 31) == 1
    # an exact zero sum rounds down to -0 when either term is negative (IEEE 754, 6.3); nearest gave +0
    sums[0] = mx.where(total == 0, mx.where(negative, -0.0, 0.0), sums[0])
    out = mx.stack(sums + _directions(product, product_error), axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = (mx.array(x) for x in data.inputs)
    data.check(np.array(bench(directed)(a, b)))
