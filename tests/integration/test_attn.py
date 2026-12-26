"""Attention over every mask layout, half type and score modification, against the definition in NumPy."""

from dataclasses import replace
from functools import partial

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


def biased(offsets):
    """The rescaled score plus an entry of a table that the function reads on the device."""
    return lambda score, b, h, i, j: rescale(score + offsets[i, j], b, h, i, j)


def reference(q, k, v, keep=True, bias=0.0, *, modify=False):
    scores = q.astype(np.float64) @ k.swapaxes(-2, -1) * q.shape[-1] ** -0.5 + bias
    if modify:
        _, h, _, j = np.indices(scores.shape)
        scores = scores * 0.75 + (h + j) * 0.125
    scores = np.where(keep, scores, -np.inf)
    peak = scores.max(-1, keepdims=True)
    weights = np.exp(scores - np.where(np.isfinite(peak), peak, 0))
    total = weights.sum(-1, keepdims=True)
    return (weights / np.where(total > 0, total, 1)) @ v


def shuffling():
    """The GPUs of this machine whose groups shuffle, which every tile of keys needs."""
    return [d for d in krn.devices() if not isinstance(d.target, CPU) and d.target.has(krn.Feature.WARP_SHUFFLE)]


def close(result, expected, tolerance=3e-5):
    np.testing.assert_allclose(result.numpy().astype(np.float64), expected, atol=min(tolerance, 3e-5), rtol=tolerance)


def masked(device, pattern, layout, dtype=T.f32):
    """The mask of `pattern` in a layout named `csr`, `coo`, `ell`, or `bsr` and the side of its blocks."""
    if layout.startswith("bsr"):
        return bsr(device, pattern, int(layout[3:]), dtype)
    return {"coo": coo, "csr": csr, "ell": ell}[layout](device, pattern, dtype)


@pytest.mark.parametrize(
    ("layout", "extra"), [(x, 0) for x in ("csr", "coo", "ell", "bsr2", "bsr4", "bsr8", "bsr16")] + [("bsr8", 37)]
)
def test_packed_key_tiles_and_replay(layout, extra):
    """Tail keys, empty rows, modifiers, a table that changes between calls and excluded NaNs on each layout."""
    rng = np.random.default_rng(116)
    pattern = rng.random((32, 80)) < 0.72
    pattern[0] = False
    pattern[3] = True
    pattern[17, 5:] = False
    b, h, i, j = np.indices((1, 2, 32, 80))
    support = pattern & (j <= i) & (i - j < 4) & ((b + h + j) % 3 != 2)
    for device in shuffling():
        width = device.target.warp_size + extra * device.target.warp_size // 32
        q, k, v = [rng.normal(size=(1, 2, n, width)).astype(np.float32) for n in (32, 80, 80)]
        query, keys = (krn.tensor(x, device=device) for x in (q, k))
        call = partial(nn.attn, mask=masked(device, pattern, layout), causal=True, mask_mod=window)
        for sign in (1, 1, 1, -1):
            values, bias = v * sign, sign * rng.normal(size=pattern.shape).astype(np.float32)
            expected = reference(q, k, values, support, bias, modify=True)
            values[:, :, 32:] = np.nan
            offsets, loaded = krn.tensor(bias, device=device), krn.tensor(values, device=device)
            close(call(query, keys, loaded, score_mod=biased(offsets)), expected)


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
    for device in krn.devices():
        inputs = (krn.tensor(x, device=device) for x in (q, k, v))
        close(nn.attn(*inputs, mask=csr(device, keep), score_mod=rescale), expected)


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
        product, result = mask @ rhs, nn.attn(query, keys, rhs, mask=mask)
        assert product.dtype == result.dtype == mask.values.dtype == dtype
        close(product, a.astype(np.float64) @ values, eps)
        close(result, attention, eps)


@pytest.mark.parametrize("layout", ["csr", "coo", "ell"])
def test_rows_with_key_sets_of_their_own(layout):
    rng = np.random.default_rng(221)
    q, k, v = [rng.uniform(-1, 1, s).astype(np.float16) for s in ((16, 97), (512, 97), (512, 100))]
    pattern = rng.random((16, 512)).argsort(axis=1) < 259
    attention = reference(q[None, None], k[None, None], v[None, None], pattern)[0, 0]
    for device in krn.devices():
        if Dtype.F16 not in device.target.storage:
            continue
        rows = masked(device, pattern, layout, T.f16)
        query, keys, values = (krn.tensor(x, device=device) for x in (q, k, v))
        close(rows @ values, pattern.astype(np.float64) @ v, 1e-3)
        close(nn.attn(query, keys, values, mask=rows), attention, 1e-3)


@pytest.mark.parametrize(("count", "length"), [(17, 127), (17, 128), (32, 255), (32, 256), (33, 289)])
@pytest.mark.parametrize("layout", ["csr", "coo", "ell"])
def test_short_vectors_follow_live_masks(layout, count, length):
    """Split keys or group rows while preserving empty rows and custom scores."""
    rng = np.random.default_rng(439)
    q, k, v = [rng.normal(size=s).astype(np.float32) for s in ((2, 4, count, 7), (2, 4, 304, 7), (2, 4, 304, 13))]
    raw = np.arange(304) < np.resize([0, 1, 33, length], count)[:, None]
    batch, head, row, col = np.indices((2, 4, *raw.shape))
    keep = (row - col < 4) & ((batch + head + col) % 3 != 2)
    for device, support in ((d, s) for d in shuffling() for s in (raw, raw[:, ::-1].copy())):
        inputs = (krn.tensor(x, device=device) for x in (q, k, v))
        call = partial(nn.attn, *inputs, mask=masked(device, support, layout), score_mod=rescale, mask_mod=window)
        expected = reference(q, k, v, support & keep, modify=True)
        for _ in range(3):
            close(call(), expected)


@pytest.mark.parametrize(
    ("depth", "values", "hint"), [(1031, 977, None), (79, 10243, None), (513, 20483, 128), (259, 10245, 2048)]
)
def test_attention_streams_features_across_panels(depth, values, hint):
    """Cover empty rows, key and feature tails, masked NaNs and replay."""
    rng = np.random.default_rng(1770)
    q, k, v = [
        rng.normal(size=s).astype(np.float32) for s in [(1, 2, 5, depth), (1, 2, 271, depth), (1, 2, 271, values)]
    ]
    pattern = rng.uniform(size=(5, 271)) < 0.72
    pattern[0], pattern[1] = False, True
    pattern[2, 3:] = False
    b, h, i, j = np.indices((1, 2, 5, 271))
    support = pattern & (i - j < 4) & ((b + h + j) % 3 != 2) & (j != 37)
    expected = reference(q, k, v, support, modify=True)
    v[:, :, 37] = np.nan
    for device in shuffling():
        mask = csr(device, pattern)
        if hint is not None:
            mask = replace(mask, longest=T.u32(hint))
        call = partial(
            nn.attn,
            *(krn.tensor(x, device=device) for x in (q, k, v)),
            mask=mask,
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
            score_mod=biased(krn.tensor(bias, device=device)),
            mask_mod=lambda b, h, i, j: (i >= 8) & ((j == 0) | (j == i) | (j == 63) | (j == 250)),
        )
        np.testing.assert_allclose(result.numpy(), expected, atol=3e-5, rtol=3e-5, equal_nan=True)
