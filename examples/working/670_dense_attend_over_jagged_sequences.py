"""Jagged attention: each document attends only over its own rows, given by runtime offsets, with no padding

The payload of every document sits end to end in Q, K and V, and `offsets` holds the start of each document and the
payload length at the end, so document d owns rows offsets[d] up to offsets[d + 1]. The kernel walks the documents, then
the query rows of each, and for every row runs two passes over the keys of its own document: the first finds the
maximum score, the second sums the exponentials and their product with V. The bounds are runtime data, so one compiled
kernel serves every length, and the single output is allocated on the host before the launch. A repeated offset is an
empty document: it has no query rows, so it writes no output rows. The tiny case has lengths [2, 0, 3] and zero Q and K,
so each row is the mean of its document's values: [3, 3, 8, 8, 8]. The second case has ragged documents of several
lengths and is checked against a float64 NumPy attention per document.

This baseline is a serial loop over rows, which is the mathematical definition and not a performance claim; a scheduled
version can flatten the query rows without changing what each document reads.

Milestone: 13
Topics: attention, jagged layouts, runtime offsets, empty documents, per-document reads
Needs: 650_dense_compute_flash_attention
"""

import itertools
import logging
import math

import numpy as np

import krn
from krn import Const, Matrix, Vector, items, kernel, struct
from krn import math as kmath
from krn import types as T

LOWEST = -1.0e30  # below every score yet finite, so a row's maximum minus it is never NaN

log = logging.getLogger("670_dense_attend_over_jagged_sequences")


@struct
class Layout:
    dims: Const[int] = 8
    values: Const[int] = 5


@kernel
def dot(q: Matrix[T.f32], k: Matrix[T.f32], row: int, key: int, dims: int):
    total = 0.0
    for j in range(dims):
        total += q[row, j] * k[key, j]
    return total


@kernel
def jagged_attention(
    s: Layout,
    q: Matrix[T.f32],
    k: Matrix[T.f32],
    v: Matrix[T.f32],
    offsets: Vector[T.u32],
    scale: T.f32,
    out: Matrix[T.f32],
) -> None:
    for document in items(offsets.shape[0] - 1):
        begin, end = offsets[document], offsets[document + 1]
        for row in range(begin, end):
            high = LOWEST
            for key in range(begin, end):
                high = max(high, dot(q, k, row, key, s.dims) * scale)
            total = 0.0
            for key in range(begin, end):
                total += kmath.exp(dot(q, k, row, key, s.dims) * scale - high)
            for c in range(s.values):
                acc = 0.0
                for key in range(begin, end):
                    acc += kmath.exp(dot(q, k, row, key, s.dims) * scale - high) * v[key, c]
                out[row, c] = acc / total


def reference(q: np.ndarray, k: np.ndarray, v: np.ndarray, offsets: np.ndarray, scale: float) -> np.ndarray:
    """Each row's softmax over the keys of its own document, in float64, one document at a time."""
    out = np.zeros((q.shape[0], v.shape[1]))
    for begin, end in itertools.pairwise(offsets):
        if begin == end:
            continue
        s = (q[begin:end].astype(np.float64) @ k[begin:end].astype(np.float64).T) * scale
        p = np.exp(s - s.max(axis=1, keepdims=True))
        out[begin:end] = (p / p.sum(axis=1, keepdims=True)) @ v[begin:end].astype(np.float64)
    return out


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    offsets = np.array([0, 2, 2, 5], np.uint32)
    tiny_v = np.array([[2], [4], [6], [8], [10]], np.float32)
    tiny_out = np.zeros((5, 1), np.float32)
    jagged_attention(
        Layout(dims=1, values=1),
        np.zeros((5, 1), np.float32),
        np.zeros((5, 1), np.float32),
        tiny_v,
        offsets,
        1.0,
        tiny_out,
    )
    np.testing.assert_allclose(tiny_out[:, 0], [3, 3, 8, 8, 8], rtol=1e-6)
    log.info("%s lengths [2, 0, 3]: the rows of each document average its values to %s", level, tiny_out[:, 0])

    rng = np.random.default_rng(0)
    offsets = np.array([0, 1, 1, 18, 19, 40, 71], np.uint32)  # lengths 1, 0, 17, 1, 21, 31: ragged, with an empty one
    rows, d, dv = int(offsets[-1]), 8, 5
    q = rng.standard_normal((rows, d)).astype(np.float32)
    k = rng.standard_normal((rows, d)).astype(np.float32)
    v = rng.standard_normal((rows, dv)).astype(np.float32)
    scale = 1 / math.sqrt(d)
    got = np.zeros((rows, dv), np.float32)
    jagged_attention(Layout(), q, k, v, offsets, scale, got)
    want = reference(q, k, v, offsets, scale)
    error = float(np.abs(got - want).max())
    assert error <= 1e-5, error
    log.info(
        "%s jagged attention over %d documents, %d rows: max abs error %.2e <= 1.00e-05",
        level,
        len(offsets) - 1,
        rows,
        error,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
