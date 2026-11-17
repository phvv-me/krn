"""Row sums and means with explicit accumulators: `Acc=` and `D=` choose the accumulator and the result apart

Each row is one tile of 16 lanes, and the lanes past a short row are invalid, so they are not counted. A float sum
accumulates in f32 by default, whatever its input dtype, and returns the dtype that `D=` names. Three rows show
what an explicit choice buys: a u8 row whose sum needs nine bits is widened with `Acc=u32`, an f32 row whose 2**24 + 1
rounds back to 2**24 is exact with `Acc=f64`, and an f16 row [2048, 1, -2048] keeps its 1 under the default f32
accumulator. The same row with `Acc=f64` and `D=f64` runs only on a target with 64-bit floats; elsewhere it runs with
`Acc=f32` and `D=f32`, and its sum is checked at float32. A random 300 by 11 block then checks the default accumulator
against float64 with the textbook bound: the error of a sum of n terms is at most (n - 1) 2**-24 sum |x|.

Milestone: 1
Topics: reductions, accumulators, ragged rows
Needs: 205_numerics_measure_math_against_error_contracts
"""

import logging

import numpy as np

import krn
from krn import Feature, block, kernel, zeros
from krn import types as T

log = logging.getLogger("210_numerics_sum_rows_with_explicit_accumulators")
UNIT = 2.0**-24  # unit roundoff of f32 with round to nearest
SEED = 0


# The type of a reduction keeps only its rank, which a store does not accept, so each kernel adds the result to a zero
# tile of the output's type before storing it. 0 + s is s, except that -0.0 becomes +0.0; no row here sums to -0.0.
@kernel
def row_sum(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_mean(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_f16(x: T.mf16, out: T.mf16) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f16, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, D=T.f16)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_f32_wide(x: T.mf32, out: T.mf64) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f64, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.f64, D=T.f64)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_f32_explicit(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.f32, D=T.f32)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_u8(x: T.mu8, out: T.mu32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.u32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.u32, D=T.u32)
    out[rows, slice(0, 1)] = total


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    rows = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    total, mean = np.zeros((2, 1), np.float32), np.zeros((2, 1), np.float32)
    row_sum[device](rows, total)
    row_mean[device](rows, mean)
    np.testing.assert_array_equal(total.ravel(), [6, 15])
    np.testing.assert_array_equal(mean.ravel(), [2, 5])
    log.info("%s rows=[[1,2,3],[4,5,6]]: sum=%s mean=%s", level, total.ravel().tolist(), mean.ravel().tolist())

    half = np.array([[2048, 1, -2048]], np.float16)
    kept = np.zeros((1, 1), np.float16)
    row_sum_f16[device](half, kept)
    np.testing.assert_array_equal(kept.ravel(), [1.0])
    log.info("%s f16 row [2048, 1, -2048], default f32 accumulator: sum=%s", level, kept.ravel().tolist())

    pair = np.array([[2.0**24, 1.0]], np.float32)
    rounded = np.zeros((1, 1), np.float32)
    row_sum[device](pair, rounded)
    np.testing.assert_array_equal(rounded.ravel(), [2.0**24])
    log.info("%s f32 row [2**24, 1], default Acc=f32: sum=%s", level, rounded.ravel().tolist())
    if device.target.has(Feature.FLOAT64):
        wide = np.zeros((1, 1), np.float64)
        row_sum_f32_wide[device](pair, wide)
        np.testing.assert_array_equal(wide.ravel(), [2.0**24 + 1])
        log.info("%s f32 row [2**24, 1], Acc=f64, D=f64: sum=%s", level, wide.ravel().tolist())
    else:
        narrow = np.zeros((1, 1), np.float32)
        row_sum_f32_explicit[device](pair, narrow)
        np.testing.assert_array_equal(narrow.ravel(), [2.0**24])
        log.info(
            "%s f32 row [2**24, 1], Acc=f32, D=f32 (no f64 on this target): sum=%s", level, narrow.ravel().tolist()
        )

    bytes_ = np.array([[200, 100, 0]], np.uint8)
    widened = np.zeros((1, 1), np.uint32)
    row_sum_u8[device](bytes_, widened)
    np.testing.assert_array_equal(widened.ravel(), [300])
    log.info("%s u8 row [200, 100, 0], Acc=u32: sum=%s, a u8 result cannot hold it", level, widened.ravel().tolist())

    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((300, 11), dtype=np.float32)
    total, mean = np.zeros((300, 1), np.float32), np.zeros((300, 1), np.float32)
    row_sum[device](values, total)
    row_mean[device](values, mean)
    exact = values.astype(np.float64)
    width = values.shape[1]
    sum_error = np.abs(total.ravel() - exact.sum(axis=1))
    sum_bound = (width - 1) * UNIT * np.abs(exact).sum(axis=1)
    mean_error = np.abs(mean.ravel() - exact.mean(axis=1))
    mean_bound = width * UNIT * np.abs(exact).max(axis=1)
    assert np.all(sum_error <= sum_bound)
    assert np.all(mean_error <= mean_bound)
    log.info(
        "%s seed %d, 300 rows of 11 f32 lanes in a 16-lane tile: worst error/bound sum %.3g, mean %.3g (both <= 1)",
        level,
        SEED,
        (sum_error / sum_bound).max(),
        (mean_error / mean_bound).max(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
