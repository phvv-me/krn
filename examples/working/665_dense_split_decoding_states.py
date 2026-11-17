"""Split decoding states: two attention partitions of one query merge into the attention over their union

Flash-Decoding splits a long key sequence into partitions, computes each partition's normalized output and its log-sum-
exp, and merges the pairs. A partition's output is normalized over its own keys, so the merge weights each one by how
much softmax mass its keys hold: with the maximum `high` of the two log-sum-exps, the weights are exp(lse - high), the
merged output is the weighted mean of the two outputs over their total, and the merged log-sum-exp is high plus the log
of that total. The kernel merges one row of states per item, so a batch of queries merges in one launch. The tiny case
is the one in the sketch: a state of value 2 with log-sum-exp ln 1 and a state of value 6 with ln 2 merge to 14/3 with
ln 3, where the unweighted mean would be 4. The second case splits the keys of random queries at a ragged point and
checks each merge against one softmax over all keys, in float64 NumPy.

Milestone: 13
Topics: attention, partial states, log-sum-exp merge, split keys
Needs: 655_dense_stream_attention_online
"""

import logging

import numpy as np

import krn
from krn import Const, Matrix, Vector, items, kernel, math, struct
from krn import types as T

log = logging.getLogger("665_dense_split_decoding_states")


@struct
class States:
    values: Const[int] = 1


@kernel
def merge(
    s: States,
    left: Matrix[T.f32],
    left_lse: Vector[T.f32],
    right: Matrix[T.f32],
    right_lse: Vector[T.f32],
    out: Matrix[T.f32],
    out_lse: Vector[T.f32],
) -> None:
    for i in items(left.shape[0]):
        high = max(left_lse[i], right_lse[i])
        wl = math.exp(left_lse[i] - high)
        wr = math.exp(right_lse[i] - high)
        total = wl + wr
        for c in range(s.values):
            out[i, c] = (left[i, c] * wl + right[i, c] * wr) / total
        out_lse[i] = high + math.log(total)


def partial(scores: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One partition's normalized output and log-sum-exp, per query row, in float64."""
    high = scores.max(axis=1, keepdims=True)
    weights = np.exp(scores - high)
    total = weights.sum(axis=1, keepdims=True)
    return (weights @ values) / total, (high + np.log(total))[:, 0]


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    one = States(values=1)
    tiny_out, tiny_lse = np.zeros((1, 1), np.float32), np.zeros(1, np.float32)
    merge(
        one,
        np.array([[2.0]], np.float32),
        np.array([0.0], np.float32),
        np.array([[6.0]], np.float32),
        np.array([np.log(2.0)], np.float32),
        tiny_out,
        tiny_lse,
    )
    np.testing.assert_allclose(tiny_out, [[14 / 3]], rtol=1e-6)
    np.testing.assert_allclose(tiny_lse, [np.log(3.0)], rtol=1e-6)
    log.info(
        "%s states (2, ln 1) and (6, ln 2) merge to %.6f with lse %.6f, not the mean 4", level, 14 / 3, tiny_lse[0]
    )

    rng = np.random.default_rng(0)
    queries, keys, split, dv = 37, 70, 23, 5  # the split is not at a tile boundary
    scores = rng.standard_normal((queries, keys)) * 3
    values = rng.standard_normal((keys, dv))
    left, left_lse = partial(scores[:, :split], values[:split])
    right, right_lse = partial(scores[:, split:], values[split:])
    got, got_lse = np.zeros((queries, dv), np.float32), np.zeros(queries, np.float32)
    merge(
        States(values=dv),
        left.astype(np.float32),
        left_lse.astype(np.float32),
        right.astype(np.float32),
        right_lse.astype(np.float32),
        got,
        got_lse,
    )
    want, want_lse = partial(scores, values)
    error = float(np.abs(got - want).max())
    lse_error = float(np.abs(got_lse - want_lse).max())
    assert error <= 1e-5 and lse_error <= 1e-4, (error, lse_error)
    log.info(
        "%s merged %d+%d keys for %d queries: max abs error %.2e <= 1.00e-05, lse error %.2e <= 1.00e-04",
        level,
        split,
        keys - split,
        queries,
        error,
        lse_error,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
