import ml_dtypes
import numpy as np
import pytest

import krn
from krn import lib
from krn.facts.targets import MatrixUnit, Target
from krn.lib.attention import _prefill, attended
from krn.lib.candidates import Declined


def _dense(q, k, v, *, causal=False):
    scores = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    if causal:
        scores = np.where(np.arange(k.shape[2]) <= np.arange(q.shape[2])[:, None], scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (weights @ v.astype(np.float64)) / weights.sum(axis=-1, keepdims=True)


@pytest.mark.hardware
@pytest.mark.parametrize(("queries", "keys"), [(1, 129), (19, 33), (35, 17)])
@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16, np.float32])
def test_upper_left_causal_attention_uses_only_the_visible_prefix(queries, keys, dtype):
    rng = np.random.default_rng(245)
    q, k, v = [rng.normal(size=(1, 8, n, d)).astype(dtype) for n, d in ((queries, 19), (keys, 19), (keys, 21))]
    expected = _dense(q, k, v, causal=True)
    for device in krn.devices():
        operands = [krn.tensor(x, device=device) for x in (q, k, v)]
        actual = lib.attention(*operands, causal=True).numpy().astype(np.float32)
        np.testing.assert_allclose(actual, expected, rtol=float(ml_dtypes.finfo(dtype).eps), atol=2e-6)
        np.testing.assert_array_equal(actual[:, :, 0], v[:, :, 0].astype(np.float32))
        if queries == 1:
            assert len(lib.explain_attention(*operands, causal=True)) == 1


@pytest.mark.hardware
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_every_attention_body_that_takes_a_call_matches_dense_softmax(dtype, causal: bool) -> None:
    rng = np.random.default_rng(3)
    q, k, v = [rng.uniform(-1, 1, (2, 3, n, 7)).astype(dtype) for n in (9, 5, 5)]
    expected = _dense(q, k, v, causal=causal)
    for device in krn.devices():
        queries, keys, values = (krn.tensor(x, device=device) for x in (q, k, v))
        bodies = [body for condition, body in attended.nodes if condition.matches(device.target)]
        for body in (*bodies, attended.portable):
            out = krn.empty(expected.shape, dtype=queries.dtype, device=device)
            try:
                body(queries, keys, values, out, causal)
            except Declined:
                continue
            label = f"{device.target.arch} {attended.labels.get(body, attended.own)}"
            eps = float(ml_dtypes.finfo(dtype).eps)
            np.testing.assert_allclose(out.numpy().astype(np.float32), expected, rtol=eps, atol=eps, err_msg=label)


@pytest.mark.hardware
def test_causal_attention_excludes_future_nan_values_from_earlier_queries():
    shape = (1, 8, 19, 16)
    q = np.ones(shape, dtype=np.float16)
    v = np.full(shape, 3, dtype=np.float16)
    v[:, :, 7] = np.nan
    for device in krn.devices():
        query, values = [krn.tensor(x, device=device) for x in (q, v)]
        result = lib.attention(query, query, values, causal=True).numpy()
        np.testing.assert_array_equal(result[:, :, :7], v[:, :, :7])


@pytest.mark.hardware
def test_attention_with_zero_keys_distinguishes_absent_and_unnormalizable_queries():
    for device in krn.devices():
        empty = krn.empty((1, 1, 0, 16), dtype=krn.T.f16, device=device)
        query = krn.empty((1, 1, 3, 16), dtype=krn.T.f16, device=device)
        assert lib.attention(empty, empty, empty, causal=True).shape == empty.shape
        with pytest.raises(ZeroDivisionError, match="no keys"):
            lib.attention(query, empty, empty, causal=True)


@pytest.mark.hardware
@pytest.mark.parametrize(
    ("queries", "keys", "width", "values"), [(5, 11, 8, 5), (17, 65, 19, 21), (1, 1, 8, 5), (1, 129, 8, 5)]
)
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize("sequence_first", [False, True], ids=["dense", "transposed"])
def test_attention_matches_dense_softmax_including_a_short_final_kv_split(
    queries, keys, width, values, dtype, sequence_first
):
    rng = np.random.default_rng(41)
    q = rng.normal(size=(2, 2, queries, width)).astype(dtype)
    k = rng.normal(size=(2, 2, keys, width)).astype(dtype)
    v = rng.normal(size=(2, 2, keys, values)).astype(dtype)
    k[:, :, -1] = 16  # one strong key in the final singleton split
    expected = _dense(q, k, v)
    for device in krn.devices():
        if sequence_first:
            tensors = [
                krn.tensor(np.ascontiguousarray(x.swapaxes(1, 2)), device=device).transpose(0, 2, 1, 3)
                for x in (q, k, v)
            ]
        else:
            tensors = [krn.tensor(x, device=device) for x in (q, k, v)]
        result = lib.attention(*tensors).numpy()
        assert result.dtype == dtype
        np.testing.assert_allclose(
            result.astype(np.float32), expected, rtol=float(ml_dtypes.finfo(dtype).eps), atol=2e-6
        )


@pytest.mark.hardware
def test_rounded_softmax_weights_preserve_small_weighted_sums():
    rng = np.random.default_rng(16)
    q, k, v = [rng.normal(size=(1, 1, 16, 16)).astype(np.float16) for _ in range(3)]
    k[:, :, -1] = 3
    expected = _dense(q, k, v)
    for device in krn.devices():
        query, key, value = [krn.tensor(x, device=device) for x in (q, k, v)]
        out = krn.empty(expected.shape, dtype=query.dtype, device=device)
        launch = krn.Blocks(1, threads=device.target.warp_size)
        _prefill(query, key.transpose(0, 1, 3, 2), value, out, 0.25, 1, 0, launch=launch)
        np.testing.assert_allclose(out.numpy().astype(np.float32), expected, rtol=np.finfo(np.float16).eps, atol=2e-6)


@pytest.mark.hardware
@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_two_score_stages_preserve_batch_head_strides_and_partial_tiles(dtype):
    rng = np.random.default_rng(16)
    q, k, v = [rng.normal(size=(2, length, 2, width)).astype(dtype) for length, width in [(17, 35), (33, 35), (33, 21)]]
    ordered = [x.swapaxes(1, 2) for x in (q, k, v)]
    expected = _dense(*ordered)
    for device in krn.devices():
        query, key, value = [krn.tensor(x, device=device).transpose(0, 2, 1, 3) for x in (q, k, v)]
        out = krn.empty(expected.shape, dtype=query.dtype, device=device)
        for first, count in ((0, 5), (5, 11)):
            launch = krn.Blocks(count, threads=device.target.warp_size)
            _prefill(query, key.transpose(0, 1, 3, 2), value, out, 35**-0.5, 2, first, launch=launch)
        np.testing.assert_allclose(
            out.numpy().astype(np.float32), expected, rtol=float(ml_dtypes.finfo(dtype).eps), atol=2e-6
        )


def test_two_score_stages_issue_global_to_shared_copies_on_hopper():
    target = Target.of("sm_90a")
    q, k, v, out = [np.empty((1, 2, 17, 64), np.float16) for _ in range(4)]
    for depth in (1, 2):
        captured = krn.debug.capture(_prefill, q, k.swapaxes(2, 3), v, out, 0.125, depth, 0, False, target=target)
        code = krn.debug.emit(captured, target, launch=krn.Blocks(16, threads=32))
        assert ("call void @llvm.nvvm.cp.async.cg.shared.global.16" in code) == (depth == 2)


@pytest.mark.hardware
@pytest.mark.parametrize(("heads", "rows"), [(65536, 2), (1, 1048561)])
def test_prefill_across_the_cuda_grid_axis_limit(heads, rows):
    q = np.zeros((1, heads, rows, 1), dtype=np.float16)
    v = ((np.arange(heads) % 127) + 1).astype(q.dtype).reshape(1, heads, 1, 1)
    devices = [device for device in krn.devices() if device.target.matrix_unit is not MatrixUnit.NONE]
    if not devices:
        pytest.skip("tiled prefill requires a matrix unit")
    for device in devices:
        query, value = [krn.tensor(x, device=device) for x in (q, v)]
        (plan,) = lib.explain_attention(query, value, value)
        assert plan.geometry["launch"] == str(krn.Blocks(65536, threads=device.target.warp_size))
        result = lib.attention(query, value, value).numpy()
        np.testing.assert_array_equal(result, np.broadcast_to(v, q.shape))


@pytest.mark.hardware
def test_explain_attention_follows_the_launches_for_empty_prefill_and_split_decoding():
    for device in krn.devices():
        kv = krn.empty((1, 1, 65, 16), dtype=krn.T.f16, device=device)
        prefill = "_attend" if device.target.matrix_unit is MatrixUnit.NONE else "_prefill"
        small = "_attend" if device.target.arch == "apple_m4" else prefill
        for rows, kernels in ((0, ()), (128, (small,)), (129, (prefill,)), (1, ("_attend", "_merge"))):
            q = krn.empty((1, 1, rows, 16), dtype=krn.T.f16, device=device)
            plans = lib.explain_attention(q, kv, kv)
            assert tuple(p.kernel for p in plans) == kernels
            if kernels == ("_prefill",):
                assert any("loop-carried tile" in decision[0] for decision in plans[0].decisions)
                assert any(name == "stages of the k loop" and value == "1" for name, value, _ in plans[0].decisions)


@pytest.mark.hardware
@pytest.mark.parametrize("queries", [1, 17])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_equal_large_scores_weight_a_short_partition_by_its_key_count(dtype, queries):
    q = np.full((1, 1, queries, 1), 2**14, dtype=dtype)
    k = np.full((1, 1, 65, 1), -(2**14), dtype=dtype)
    v = np.zeros_like(k)
    v[0, 0, -1, 0] = 65
    for device in krn.devices():
        result = lib.attention(*(krn.tensor(x, device=device) for x in (q, k, v))).numpy()
        np.testing.assert_array_equal(result, np.ones_like(q), err_msg=device.target.arch)


@pytest.mark.hardware
@pytest.mark.parametrize(
    ("heads", "keys", "example"), [(1, 257, "flash_decode"), (65536, 1, "flash_decode"), (65536, 1, "sdpa")]
)
def test_triton_attention_includes_the_last_key_for_every_head(heads, keys, example):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("the Triton attention comparison requires a CUDA device")
    pytest.importorskip("triton")
    if example == "sdpa":
        from tests.bench.L1_097_scaled_dot_product_attention._triton import attention
    else:
        from tests.bench.flash_attention._triton import attention

    q = torch.full((1, heads, 1, 64), 2.0**14, device="cuda", dtype=torch.float32)
    k = q.expand(1, heads, keys, 64).contiguous()
    v = torch.zeros_like(k)
    expected = (torch.arange(heads, device=q.device) % 127 + 1).reshape(1, heads, 1, 1).expand_as(q).to(q.dtype)
    v[:, :, -1:] = expected * keys
    torch.testing.assert_close(attention(q, k, v), expected, rtol=torch.finfo(q.dtype).eps, atol=0)
