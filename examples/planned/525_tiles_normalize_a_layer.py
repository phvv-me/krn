"""Layer normalization: each row is centered on its mean, scaled by its population standard deviation, then weighted

A block owns one row of eight columns, and the seven-column rows of the fixture leave one invalid lane, which the mean
ignores: the statistics see the valid lanes only, so the ragged width needs no padding value. The variance is the mean
of the squared deviations (population variance, not the sample one). The weight and the bias are 1-D tiles along the
columns, so they broadcast over the rows. The fixture is exact in float32: x = [[1, 3]] with weight [2, 2], bias [1, 1]
and epsilon 3 gives [[0, 2]], because the variance is 1 and the square root of 1 + 3 is 2. Only the forward pass is
here; the backward pass is a separate contract. Not shown: a refusal for a weight or bias whose length is not the
columns of `x`. No annotation says that length yet (#api-shapes), so such a weight is read past its end on the device;
the device does not check indices (math-semantics rule 13), and example 445 shows the sanitizer that finds that read.

Milestone: 5
Topics: row statistics, population variance, broadcasting along rows, invalid lanes, epsilon
Needs: 515_tiles_write_a_row_softmax
"""

import logging

import numpy as np

import krn
from krn import Matrix, Vector, block, empty_like, kernel
from krn import types as T

log = logging.getLogger("525_tiles_normalize_a_layer")


@kernel
def layer_norm(x: Matrix[T.f32], weight: Vector[T.f32], bias: Vector[T.f32], eps: T.f32) -> Matrix[T.f32]:
    y = empty_like(x)
    rows, cols = block.tile(1, 8)
    values = x[rows, cols]
    centered = values - values.mean(axis=1, keepdims=True)
    variance = (centered * centered).mean(axis=1, keepdims=True)
    y[rows, cols] = centered / (variance + eps).sqrt() * weight[cols] + bias[cols]
    return y


def reference(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    v = x.astype(np.float64)
    centered = v - v.mean(axis=1, keepdims=True)
    variance = (centered * centered).mean(axis=1, keepdims=True)
    return centered / np.sqrt(variance + eps) * weight + bias


def main() -> None:
    level = f"[device {krn.device().target.arch}]"

    tiny = layer_norm(
        np.array([[1, 3]], np.float32), np.array([2, 2], np.float32), np.array([1, 1], np.float32), np.float32(3)
    ).numpy()
    np.testing.assert_array_equal(tiny, [[0, 2]])
    log.info("%s x=[[1, 3]], weight=[2, 2], bias=[1, 1], eps=3 -> %s", level, tiny.tolist())

    rng = np.random.default_rng(0)
    x = (rng.standard_normal((13, 7)) * 2 + 1000).astype(np.float32)  # 7 columns, and a large common offset
    weight, bias = rng.standard_normal(7).astype(np.float32), rng.standard_normal(7).astype(np.float32)
    y = layer_norm(x, weight, bias, np.float32(1e-5)).numpy()
    np.testing.assert_allclose(y, reference(x, weight, bias, 1e-5), rtol=2**-10, atol=2**-10)
    log.info("%s layer norm of %d rows of %d columns agrees with the float64 reference", level, *x.shape)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
