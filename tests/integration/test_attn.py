"""Attention over every mask layout, head group, half type and score modification, against the definition in NumPy."""

from dataclasses import replace
from functools import partial
from itertools import pairwise

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import T, kernel, nn
from krn.facts.targets import CPU, Dtype
from krn.la.sparse import bsr, coo, csr, ell


@kernel
def window(b: T.i64, h: T.i64, i: T.i64, j: T.i64) -> bool:
    return (i - j) < 4 and (b + h + j) % 3 != 2


@kernel
def rescale(score: T.f32, b: T.i64, h: T.i64, i: T.i64, j: T.i64) -> T.f32:
    return score * 0.75 + T.f32(h + j) * 0.125


def reference(q, k, v, keep=True, bias=0.0, scale=None, modify=False):
    groups = q.shape[1] // k.shape[1]
    scores = q.astype(np.float64) @ np.repeat(k, groups, axis=1).swapaxes(-2, -1)
    scores = scores * (q.shape[-1] ** -0.5 if scale is None else scale) + bias
    if modify:
        _, h, _, j = np.indices(scores.shape)
        scores = scores * 0.75 + (h + j) * 0.125
    scores = np.where(keep, scores, -np.inf)
    peak = scores.max(-1, keepdims=True)
    weights = np.exp(scores - np.where(np.isfinite(peak), peak, 0))
    total = weights.sum(-1, keepdims=True)
    return (weights / np.where(total > 0, total, 1)) @ np.repeat(v, groups, axis=1)


def shuffling():
    """The GPUs of this machine whose groups shuffle, which every tile of keys needs."""
    return [d for d in krn.devices() if not isinstance(d.target, CPU) and d.target.has(krn.Feature.WARP_SHUFFLE)]


def close(result, expected, tolerance=3e-5):
    np.testing.assert_allclose(result.numpy().astype(np.float64), expected, atol=min(tolerance, 3e-5), rtol=tolerance)


@pytest.mark.parametrize("width", [8, 32])
def test_packed_attention_rebinds_bias_and_scale(width: int) -> None:
    rng = np.random.default_rng(24)
    q, k, v = [rng.normal(size=s).astype(np.float32) for s in [(1, 4, 13, width), (1, 2, 21, width), (1, 2, 21, 5)]]
    pattern = rng.random((13, 21)) < 0.65
    pattern[0] = False
    bias = rng.normal(size=(13, 21)).astype(np.float32)
    for device in krn.devices():
        mask = csr(device, pattern)
        inputs = tuple(krn.tensor(x, device=device) for x in (q, k, v))
        for scale, sign in [(1, 1)] * 4 + [(1, -1), (0.375, 1)]:
            offsets = krn.tensor(sign * bias, device=device)
            result = nn.attn(*inputs, mask=mask, bias=offsets, scale=scale)
            close(result, reference(q, k, v, pattern, sign * bias, scale))


@pytest.mark.parametrize(
    ("layout", "extra"), [(x, 0) for x in ("csr", "coo", "ell", "bsr2", "bsr4", "bsr8", "bsr16")] + [("bsr8", 37)]
)
def test_packed_key_tiles_and_replay(layout, extra):
    """Tail keys, empty rows, modifiers, grouped heads and excluded NaNs on each layout."""
    rng = np.random.default_rng(116)
    pattern = rng.random((32, 80)) < 0.72
    pattern[0] = False
    pattern[3] = True
    pattern[17, 5:] = False
    b, h, i, j = np.indices((1, 2, 32, 80))
    support = pattern & (j <= i) & (i - j < 4) & ((b + h + j) % 3 != 2)
    for device in shuffling():
        group = device.target.warp_size
        spare = extra * group // 32
        q, k, v = [
            rng.normal(size=shape).astype(np.float32)
            for shape in ((1, 2, 32, group + spare), (1, 1, 80, group + spare), (1, 1, 80, group + 2 * spare))
        ]
        bias = rng.normal(size=pattern.shape).astype(np.float32)
        query, keys, offset = (krn.tensor(x, device=device) for x in (q, k, bias))
        call = partial(
            nn.attn, mask=masked(device, pattern, layout), bias=offset, causal=True, score_mod=rescale, mask_mod=window
        )
        for tile, sign in [(4, 1)] * 3 + [(4, -1), (1, 1), (8, -1)]:
            values = v * sign
            expected = reference(q, k, values, support, bias, 0.25, modify=True)
            values[:, :, 32:] = np.nan
            loaded = krn.tensor(values, device=device)
            close(call(query, keys, loaded, scale=0.25, lanes=group * 2, key_tile=tile), expected)


def masked(device, pattern, layout, dtype=None):
    """The mask of `pattern` in a layout named `csr`, `coo`, `ell`, or `bsr` and the side of its blocks."""
    typed = () if dtype is None else (dtype,)
    if layout.startswith("bsr"):
        return bsr(device, pattern, int(layout[3:]), *typed)
    if layout == "coo":
        return coo(device, pattern, *typed, ordered=True)
    return {"csr": csr, "ell": ell}[layout](device, pattern, *typed)


def test_a_key_tile_is_refused_by_name_where_no_group_shuffles() -> None:
    q, k, v = (np.ones((1, 1, n, 8), np.float32) for n in (4, 16, 16))
    for device in krn.devices():
        if device not in shuffling():
            mask = csr(device, np.ones((4, 16), bool))
            with pytest.raises(ValueError, match="key_tile"):
                nn.attn(*(krn.tensor(x, device=device) for x in (q, k, v)), mask=mask, key_tile=4)


@pytest.mark.parametrize(
    ("width", "values"), [(1, 1), (10, 10), (7, 13), (33, 64), (100, 95), (64, 100), (129, 255), (1000, 977)]
)
def test_key_tiles_of_features_that_leave_lanes_empty(width, values):
    rng = np.random.default_rng(915)
    q, k, v = [rng.normal(size=(1, 1, n, d)).astype(np.float32) for n, d in [(16, width), (256, width), (256, values)]]
    keep = rng.uniform(size=(16, 256)) < 0.8
    keep[0] = False
    keep[:, 67] = False
    v[:, :, 67] = np.nan
    expected = reference(q, k, np.nan_to_num(v), keep, modify=True)
    for device in shuffling():
        stripes = -(-max(width, values) // device.target.warp_size)
        call = partial(nn.attn, *(krn.tensor(x, device=device) for x in (q, k, v)), mask=csr(device, keep))
        if stripes > 32:
            with pytest.raises(ValueError, match="register budget"):
                call(key_tile=2, score_mod=rescale)
            continue
        close(call(key_tile=2 if stripes > 4 else 8, score_mod=rescale), expected)
        close(call(score_mod=rescale), expected)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_over_segments_of_uneven_lengths(shared, causal):
    rng = np.random.default_rng(814)
    qs = (0, 3) if shared else (0, 3, 5, 5, 9)
    ks = (0, 4, 4, 7, 76)
    arrays = [rng.normal(size=shape).astype(np.float32) for shape in [(qs[-1], 4, 7), (ks[-1], 2, 7), (ks[-1], 2, 35)]]
    q, k, v = arrays
    result = []
    for b, (begin, end) in enumerate(pairwise(ks)):
        x = q if shared else q[qs[b] : qs[b + 1]]
        if begin == end:
            result.append(np.zeros((len(x), 4, 35)))
            continue
        h, i, j = np.indices((4, len(x), end - begin))
        keep = (i - j < 4) & ((b + h + j) % 3 != 2) & ((j <= i) if causal else True)
        query, keys, values = (a.transpose(1, 0, 2)[None] for a in (x, k[begin:end], v[begin:end]))
        result.append(reference(query, keys, values, keep, scale=0.5, modify=True)[0].transpose(1, 0, 2))
    for device in krn.devices():
        plan = nn.segments(qs, ks, broadcast_q=shared, device=device)
        inputs = [krn.tensor(a, device=device) for a in arrays]
        out = nn.attn(*inputs, segments=plan, causal=causal, scale=0.5, score_mod=rescale, mask=window)
        close(out, np.concatenate(result))


@pytest.mark.parametrize(
    ("host", "dtype", "storage"), [(np.float16, T.f16, Dtype.F16), (ml_dtypes.bfloat16, T.bf16, Dtype.BF16)]
)
@pytest.mark.parametrize("layout", ["csr", "coo", "ell", "bsr2", "bsr4", "bsr8", "bsr16"])
def test_half_packed_products_and_attention(host, dtype, storage, layout):
    """Use the same half-precision operand for a product and a masked softmax."""
    rng = np.random.default_rng(131)
    a, q, k, v = [rng.uniform(-1, 1, s).astype(host) for s in ((16, 192), (16, 97), (192, 97), (192, 101))]
    a[0] = 0
    a[1, 1:] = 0
    a[2, 77:] = 0
    a[4:8, 32:96] = 0
    values = v.astype(np.float64)
    attention = reference(q[None, None], k[None, None].astype(np.float64), values[None, None], a != 0)[0, 0]
    eps = float(ml_dtypes.finfo(host).eps)
    for device in krn.devices():
        if storage not in device.target.storage:
            continue
        mask = masked(device, a, layout, dtype)
        query, keys, rhs = (krn.tensor(x, device=device) for x in (q, k, v))
        with krn.configure(dispatch=krn.Dispatch(mode="ours")):
            product, result = mask @ rhs, nn.attn(query, keys, rhs, mask=mask)
        assert product.dtype == result.dtype == mask.values.dtype == dtype
        close(product, a.astype(np.float64) @ values, eps)
        close(result, attention, eps)


@pytest.mark.parametrize("layout", ["csr", "coo", "ell"])
def test_rows_with_key_sets_of_their_own(layout):
    """The planned schedule and one lane a row give the same values over the same independent key sets."""
    rng = np.random.default_rng(221)
    q, k, v = [rng.uniform(-1, 1, s).astype(np.float16) for s in ((16, 97), (512, 97), (512, 100))]
    pattern = rng.random((16, 512)).argsort(axis=1) < 259
    attention = reference(q[None, None], k[None, None], v[None, None], pattern)[0, 0]
    for device in krn.devices():
        if Dtype.F16 not in device.target.storage:
            continue
        rows = masked(device, pattern, layout, T.f16)
        query, keys, values = (krn.tensor(x, device=device) for x in (q, k, v))
        with krn.configure(dispatch=krn.Dispatch(mode="ours")):
            close(rows @ values, pattern.astype(np.float64) @ v, 1e-3)
            close(nn.attn(query, keys, values, mask=rows), attention, 1e-3)
        close(nn.attn(query, keys, values, mask=rows, lanes=1), attention, 1e-3)


@pytest.mark.parametrize(
    ("host", "dtype", "storage"), [(np.float16, T.f16, Dtype.F16), (ml_dtypes.bfloat16, T.bf16, Dtype.BF16)]
)
def test_a_planned_block_product_replays_over_a_partial_panel(host, dtype, storage):
    rng = np.random.default_rng(827)
    left = rng.integers(-1, 2, (48, 272)).astype(host)
    left[:16] = 0
    left[16:32, 16:] = 0
    right = rng.integers(-1, 2, (272, 99)).astype(host)
    expected = left.astype(np.float64) @ right.astype(np.float64)
    for device in krn.devices():
        if storage not in device.target.storage:
            continue
        rows = bsr(device, left, 16, dtype)
        narrow, wide = (krn.tensor(right[:, :n].copy(), device=device) for n in (64, 99))
        with krn.configure(dispatch=krn.Dispatch(mode="ours")):
            results = (rows @ narrow, rows @ wide, krn.la.plan_matmul(rows, wide)())
        for result in results:
            np.testing.assert_array_equal(result.numpy().astype(np.float64), expected[:, : result.shape[1]])


@pytest.mark.parametrize(("count", "length"), [(17, 127), (17, 128), (32, 255), (32, 256), (33, 289)])
@pytest.mark.parametrize("storage", [csr, ell, partial(coo, ordered=True)])
def test_short_vectors_follow_live_masks(storage, count, length):
    """Split keys or group rows while preserving empty rows and custom scores."""
    rng = np.random.default_rng(439)
    q, k, v = [rng.normal(size=s).astype(np.float32) for s in ((2, 4, count, 7), (2, 2, 304, 7), (2, 2, 304, 13))]
    raw = np.arange(304) < np.resize([0, 1, 33, length], count)[:, None]
    bias = rng.normal(size=(count, 304)).astype(np.float32)
    batch, head, row, col = np.indices((2, 4, *raw.shape))
    keep = (row - col < 4) & ((batch + head + col) % 3 != 2)
    for device, support in ((d, s) for d in shuffling() for s in (raw, raw[:, ::-1].copy())):
        inputs = (krn.tensor(x, device=device) for x in (q, k, v))
        modified = {"bias": krn.tensor(bias, device=device), "score_mod": rescale, "mask_mod": window}
        call = partial(nn.attn, *inputs, mask=storage(device, support), **modified)
        expected = reference(q, k, v, support & keep, bias, modify=True)
        for _ in range(3):
            close(call(), expected)
        close(call(lanes=device.target.warp_size), expected)


@pytest.mark.parametrize(
    ("depth", "values", "hint"), [(1031, 977, None), (79, 10243, None), (513, 20483, 128), (259, 10245, 2048)]
)
def test_attention_streams_features_across_panels(depth, values, hint):
    """Cover empty rows, key and feature tails, grouped heads, masked NaNs and replay."""
    rng = np.random.default_rng(1770)
    q, k, v = [
        rng.normal(size=s).astype(np.float32) for s in [(1, 2, 5, depth), (1, 1, 271, depth), (1, 1, 271, values)]
    ]
    pattern = rng.uniform(size=(5, 271)) < 0.72
    pattern[0], pattern[1] = False, True
    pattern[2, 3:] = False
    bias = rng.normal(size=(1, 1, 1, 271)).astype(np.float32)
    b, h, i, j = np.indices((1, 2, 5, 271))
    support = pattern & (i - j < 4) & ((b + h + j) % 3 != 2) & (j != 37)
    expected = reference(q, k, v, support, bias, modify=True)
    v[:, :, 37] = np.nan
    for device in shuffling():
        mask = csr(device, pattern)
        if hint is not None:
            mask = replace(mask, longest=T.u32(hint))
        call = partial(
            nn.attn,
            *(krn.tensor(x, device=device) for x in (q, k, v)),
            mask=mask,
            bias=krn.tensor(bias, device=device),
            score_mod=rescale,
            mask_mod=lambda b, h, i, j: window(b, h, i, j) and j != 37,
        )
        for _ in range(2):
            close(call(), expected)


def test_grouped_visibility_skips_only_excluded_keys() -> None:
    """Preserve partly visible steps, empty peers and excluded NaNs on repeated calls."""
    rng = np.random.default_rng(7801)
    q, k, v = [
        rng.normal(size=(1, 1, n, width)).astype(np.float32) for n, width in ((16, 1057), (251, 1057), (251, 2091))
    ]
    i, j = np.indices((16, 251))
    support = (i >= 8) & ((j == 0) | (j == i) | (j == 63) | (j == 250))
    bias = np.zeros((16, 251), dtype=np.float32)
    bias[:, 63] = -np.inf
    v[0, 0, [11, 63, 128], 1] = np.nan
    for device, causal in ((d, c) for d in shuffling() for c in (False, True, False)):
        expected = reference(q, k, np.nan_to_num(v), support & ((j <= i) if causal else True), bias, modify=True)
        expected[0, 0, 11, 1] = np.nan
        result = nn.attn(
            *(krn.tensor(x, device=device) for x in (q, k, v)),
            mask=csr(device, np.ones((16, 251), dtype=bool), T.f32),
            causal=causal,
            bias=krn.tensor(bias, device=device),
            mask_mod=lambda b, h, i, j: (i >= 8) & ((j == 0) | (j == i) | (j == 63) | (j == 250)),
            score_mod=rescale,
        )
        np.testing.assert_allclose(result.numpy(), expected, atol=3e-5, rtol=3e-5, equal_nan=True)
