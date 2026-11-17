"""Softmax for rows longer than a tile, with no padding value and no mask

Two passes over the row in column chunks: the first keeps a running maximum `m` and running sum `s` (the online form
of FlashAttention), the second writes the normalized values into `y`, the array the kernel returns. `y = empty_like(x)`
takes the shape and the float16 type of `x`, each row block covers its rows with `block.tile`, and the column chunks
cover the rest: `pipelined(extent, tile)` yields the chunks as slices and the last one is ragged. An out-of-bounds lane
is invalid and therefore neutral in `math.max` and `sum`: it can never be the maximum and adds nothing, where padding
with zeros would silently corrupt the maximum. The running maximum starts at `-math.inf`, so the first chunk always
wins. The float16 result is checked against a float32 NumPy softmax with a relative tolerance of 2**-10,
one float16 rounding of each value, and an absolute floor of 1e-7 for the tiny probabilities.

Milestone: 4
Topics: tiles, reductions, invalid lanes, chunked loops
Needs: 110_language_write_gelu_with_a_bias_in_tile_style
"""

import logging

import numpy as np

import krn
from krn import Const, Matrix, block, empty_like, kernel, math, pipelined, struct, zeros
from krn import types as T

log = logging.getLogger("520_tiles_softmax_rows_longer_than_a_tile")


@struct
class RowTiling:
    rows: Const[int] = 4
    cols: Const[int] = 1024


@kernel
def softmax_long_rows(t: RowTiling, x: Matrix[T.f16]) -> Matrix[T.f16]:
    y = empty_like(x)
    rows = block.tile(t.rows)
    m = zeros(T.f32, t.rows, 1) + (-math.inf)
    s = zeros(T.f32, t.rows, 1)
    for cs in pipelined(x.shape[1], t.cols):  # column chunks, the last one ragged
        v = x[rows, cs].to(T.f32)
        m_new = math.max(m, v.max(keepdims=True))
        # one rounding, as the rescale-and-add is
        s = math.fma(s, (m - m_new).exp(), (v - m_new).exp().sum(keepdims=True))
        m = m_new
    for cs in pipelined(x.shape[1], t.cols):
        y[rows, cs] = (x[rows, cs].to(T.f32) - m).exp().div(s).to(x.dtype)
    return y


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    rng = np.random.default_rng(0)
    source = (rng.standard_normal((6, 2500)) * 4).astype(np.float16)  # 2500 columns: two full chunks and a ragged one
    y = softmax_long_rows(RowTiling(), source).numpy()
    v = source.astype(np.float32)
    e = np.exp(v - v.max(axis=1, keepdims=True))
    np.testing.assert_allclose(y.astype(np.float32), e / e.sum(axis=1, keepdims=True), rtol=2**-10, atol=1e-7)
    log.info("%s softmax of %d rows of %d columns agrees with numpy", level, *source.shape)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
