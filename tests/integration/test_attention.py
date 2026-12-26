import ml_dtypes
import numpy as np
import pytest

import krn
from krn.ops.attention.call import attended
from krn.ops.candidates import Declined

from ..helpers.named_refusals import computing


def _dense(q, k, v, *, causal=False):
    scores = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    if causal:
        scores = np.where(np.arange(k.shape[2]) <= np.arange(q.shape[2])[:, None], scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (weights @ v.astype(np.float64)) / weights.sum(axis=-1, keepdims=True)


def _each_body(device, q, k, v, causal: bool):
    """The label and the result of each body of attention that takes the call on `device`."""
    queries, keys, values = (krn.tensor(x, device=device) for x in (q, k, v))
    bodies = [body for condition, body in attended.nodes if condition.matches(device.target)]
    for body in (*bodies, attended.portable):
        out = krn.empty((*q.shape[:3], v.shape[3]), dtype=queries.dtype, device=device)
        try:
            body(queries, keys, values, out, causal=causal)
        except Declined:
            assert body is not attended.portable, "krn's own body takes every call"
            continue
        yield f"{device.target.arch} {attended.labels.get(body, attended.own)}", out.numpy().astype(np.float32)


@pytest.mark.hardware
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize(
    ("rows", "keys"), [(9, 5), (70_000, 6), (1, 1_300)], ids=["small", "past-the-grid-rows", "one-row-in-chunks"]
)
def test_every_attention_body_that_takes_a_call_matches_dense_softmax(
    rows: int, keys: int, dtype, causal: bool
) -> None:
    rng = np.random.default_rng(3)
    q, k, v = [rng.uniform(-1, 1, (2, 3, n, 7)).astype(dtype) for n in (rows, keys, keys)]
    expected = _dense(q, k, v, causal=causal)
    bound = 4 * float(ml_dtypes.finfo(dtype).eps)
    for device in computing(dtype):
        for label, actual in _each_body(device, q, k, v, causal):
            np.testing.assert_allclose(actual, expected, rtol=bound, atol=bound, err_msg=label)


@pytest.mark.hardware
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize(
    ("rows", "keys", "width"),
    [(8, 100, 132), (1, 17, 130), (7, 333, 257), (64, 1, 4096)],
    ids=["a-hundred-wide-keys", "even-width", "odd-width", "one-wide-key"],
)
def test_every_attention_body_matches_dense_softmax_at_the_sizes_a_vendor_kernel_fails(
    rows: int, keys: int, width: int, dtype, causal: bool
) -> None:
    """MPS's own attention kernel was wrong above 128 values that are no multiple of 4, and for 97 to 112 keys over 8
    rows or more, and ended the process on one key of 4,095 values or more
    (docs/upstream/apple-mpsgraph-attention-kernel)."""
    rng = np.random.default_rng(5)
    q, k, v = [rng.standard_normal((1, 2, n, width)).astype(dtype) for n in (rows, keys, keys)]
    expected = _dense(q, k, v, causal=causal)
    bound = float(ml_dtypes.finfo(dtype).eps) + 1e-4
    for device in computing(dtype):
        for label, actual in _each_body(device, q, k, v, causal):
            np.testing.assert_allclose(actual, expected, rtol=bound, atol=bound, err_msg=label)
