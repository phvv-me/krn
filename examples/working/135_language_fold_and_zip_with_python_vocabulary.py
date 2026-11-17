"""Python's vocabulary inside a kernel: folds, zip, reversed ranges, enumerate and comprehensions, checked against NumPy

A kernel reads like the Python it is written in, and capture turns each construct into the loops and values the
hardware has. `max(abs(v) for v in row)` is a loop that keeps the larger, and `sum(... for ... if ...)` filters as it
adds. Two ranges zipped together step in pairs, `reversed(range(n))` and a negative step walk down, `zip` pairs a
tuple of weights with registers, and a list of four values is a fixed-length sequence of registers that unpacks,
comprehends and enumerates. Three of the 300 rows are all positive, so a fold that answers a constant fails. Each
kernel's result is checked against NumPy on the card. The row count is not a multiple of the block, so the last block
is ragged.

Milestone: 1
Topics: Python vocabulary, folds, zip, reversed ranges, enumerate, register sequences
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import items, kernel
from krn import types as T

log = logging.getLogger("135_language_fold_and_zip_with_python_vocabulary")


@kernel
def row_stats(x: T.mf32, stats: T.mf32, votes: T.mu32) -> None:
    """A row to a thread; each fold is a loop over the row that keeps what its name says."""
    for r in items(x.shape[0]):
        stats[r, 0] = max(abs(x[r, c]) for c in range(x.shape[1]))
        stats[r, 1] = min(x[r, c] for c in range(x.shape[1]))
        stats[r, 2] = sum(x[r, c] for c in range(x.shape[1]) if x[r, c] > 0.0)
        votes[r, 0] = T.u32(any(x[r, c] < 0.0 for c in range(x.shape[1])))
        votes[r, 1] = T.u32(all(x[r, c] < 3.0 for c in range(x.shape[1])))


@kernel
def pair_products(x: T.vf32, out: T.vf32) -> None:
    """Two strided ranges step together: x[i] x[i + 1] + x[i + 2] x[i + 3] + ..., four pairs from a runtime start."""
    for i in items(out.shape[0]):
        out[i] = sum(x[a] * x[b] for a, b in zip(range(i, i + 8, 2), range(i + 1, i + 9, 2), strict=False))


@kernel
def horner(coeff: T.vf32, x: T.vf32, up: T.vf32, down: T.vf32) -> None:
    """Horner's rule from the highest coefficient down, written both ways: `reversed(range(n))` and a negative step."""
    for i in items(x.shape[0]):
        high = T.f32(0.0)
        low = T.f32(0.0)
        for c in reversed(range(coeff.shape[0])):
            high = high * x[i] + coeff[c]
        for c in range(coeff.shape[0] - 1, -1, -1):
            low = low * x[i] + coeff[c]
        up[i] = high
        down[i] = low


@kernel
def taps(x: T.vf32, smooth: T.vf32, spread: T.vf32, scaled: T.mf32) -> None:
    """Four neighbors in registers: `zip` with a tuple of weights, unpacking, a comprehension and an enumerate."""
    for i in items(smooth.shape[0]):
        around = [x[i], x[i + 1], x[i + 2], x[i + 3]]
        smooth[i] = sum(w * v for w, v in zip((0.1, 0.2, 0.3, 0.4), around, strict=False))
        first, *rest = around
        centered = [v - first for v in rest]
        spread[i] = max(centered) - min(centered)
        for k, v in enumerate(around):
            scaled[i, k] = v * T.f32(len(around) - k)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(61)

    rows, columns = 300, 9
    a = (rng.standard_normal((rows, columns)) * 2).astype(np.float32)
    a[:3] = np.abs(a[:3]) + 0.25  # three all-positive rows: a fold that answers a constant fails here
    stats, votes = np.zeros((rows, 3), np.float32), np.zeros((rows, 2), np.uint32)
    row_stats[device](a, stats, votes)
    expected = np.stack([np.abs(a).max(1), a.min(1), np.where(a > 0, a, 0).sum(1)], 1)
    np.testing.assert_allclose(stats, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(votes, np.stack([(a < 0).any(1), (a < 3.0).all(1)], 1))
    log.info("%s %-14s agrees with numpy on %d rows", level, "max, min, sum", rows)

    v = rng.standard_normal(308).astype(np.float32)
    products = np.zeros(300, np.float32)
    pair_products[device](v, products)
    want = np.array([(v[i : i + 8 : 2] * v[i + 1 : i + 9 : 2]).sum() for i in range(300)])
    np.testing.assert_allclose(products, want, rtol=1e-5, atol=1e-6)
    log.info("%s %-14s agrees with numpy", level, "zip of ranges")

    coeff = rng.standard_normal(5).astype(np.float32)
    points = rng.uniform(-1, 1, 300).astype(np.float32)
    up, down = np.zeros(300, np.float32), np.zeros(300, np.float32)
    horner[device](coeff, points, up, down)
    want = np.polynomial.polynomial.polyval(points.astype(np.float64), coeff.astype(np.float64))
    np.testing.assert_allclose(up, want, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(down, want, rtol=1e-5, atol=1e-6)
    log.info("%s %-14s agrees with numpy, both directions", level, "reversed")

    smooth, spread = np.zeros(300, np.float32), np.zeros(300, np.float32)
    scaled = np.zeros((300, 4), np.float32)
    taps[device](v, smooth, spread, scaled)
    windows = np.stack([v[i : i + 4] for i in range(300)])
    np.testing.assert_allclose(smooth, windows @ np.array([0.1, 0.2, 0.3, 0.4], np.float32), rtol=1e-5, atol=1e-6)
    spans = windows[:, 1:] - windows[:, :1]
    np.testing.assert_allclose(spread, spans.max(1) - spans.min(1), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(scaled, windows * np.array([4, 3, 2, 1], np.float32), rtol=1e-5, atol=1e-6)
    log.info("%s %-14s agrees with numpy: unpacking, a comprehension, enumerate", level, "taps")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
