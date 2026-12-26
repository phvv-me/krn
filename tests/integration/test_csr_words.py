"""Compare compressed rows with aligned and strided right operands."""

from dataclasses import replace

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import T
from krn.facts.targets import Dtype
from krn.la.sparse import bsr, coo, csr, ell

from .test_structured_product import advance_last_key, flip_sign


def ordered(device, left, dtype):
    return coo(device, left, dtype, ordered=True)


@pytest.mark.parametrize(
    ("host", "dtype", "storage"), [(np.float16, krn.T.f16, Dtype.F16), (ml_dtypes.bfloat16, krn.T.bf16, Dtype.BF16)]
)
@pytest.mark.parametrize("width", [68, 100, 101, 128])
@pytest.mark.parametrize("pack", [csr, ell, ordered])
def test_independent_rows_read_live_words_on_odd_rows(host, dtype, storage, width, pack):
    """Check partial key groups, empty rows and the last warp in a block."""
    rng = np.random.default_rng(842)
    lengths = np.array([0, 1, 31, 32, 33, 63, 64, 65, 271])
    keep = rng.random((len(lengths), 288)).argsort(axis=1) < lengths[:, None]
    left = (keep * rng.choice([-1, 1], keep.shape)).astype(host)
    right = rng.choice([-1, 1], (288, width)).astype(host)
    expected = left.astype(np.float64) @ right.astype(np.float64)
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        for device in krn.devices():
            if storage not in device.target.storage:
                continue
            rows = pack(device, left, dtype)
            rhs = krn.tensor(right.copy(), device=device)
            plan = krn.la.plan_matmul(rows, rhs)
            direct = rows @ rhs
            replay = plan()
            np.testing.assert_array_equal(direct.numpy().astype(np.float64), expected)
            np.testing.assert_array_equal(replay.numpy().astype(np.float64), expected)
            flip_sign(rhs)
            np.testing.assert_array_equal(plan().numpy().astype(np.float64), -expected)
            if device.target.arch in ("sm_86", "sm_110a", "sm_120a"):
                check_word_replay(rows, right, device, expected)


def check_word_replay(rows, right, device, expected):
    """Alternate fresh allocations and compare with a transposed view."""
    for sign in (1, -1, 1, -1):
        rhs = krn.tensor((right * sign).astype(right.dtype), device=device)
        np.testing.assert_array_equal((rows @ rhs).numpy().astype(np.float64), sign * expected)
    strided = krn.tensor(right.T.copy(), device=device).T
    np.testing.assert_array_equal((rows @ strided).numpy().astype(np.float64), expected)


@pytest.mark.hardware
@pytest.mark.parametrize("width", [129, 1000, 1024, 1025])
@pytest.mark.parametrize(
    "layout", ["shared", "ragged", "stale", "bsr16", "bsr8", "bsr4", "bsr2", "csr", "coo", "ordered", "ell"]
)
@pytest.mark.parametrize(("host", "dtype"), [(np.float16, T.f16), (ml_dtypes.bfloat16, T.bf16)])
def test_wide_panels_match_live_rows_and_record_limits(device, width, layout, host, dtype):
    if device.target.arch not in ("sm_86", "sm_110a", "sm_120a"):
        pytest.skip("requires a wide CUDA product schedule")
    rng = np.random.default_rng(617)
    left = wide_rows(rng, layout).astype(host)
    right = rng.choice([-1, 1], (320, width)).astype(host)
    matrix = pack_wide(device, left, dtype, layout)
    rhs = krn.tensor(right, device=device)
    expected = left.astype(np.float64) @ right.astype(np.float64)
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        verify_wide_product(matrix, rhs, expected)


def wide_rows(rng, layout):
    if layout in ("csr", "coo", "stale"):
        lengths = np.resize([0, 1, 31, 32, 63, 64, 65, 257], 24 if layout == "stale" else 19)
    elif layout in ("ragged", "bsr8", "bsr4", "bsr2"):
        lengths = np.repeat([0, 129, 257, 317], 8)
    else:
        lengths = np.full(32, 256)
    signs = rng.choice([-1, 1], (len(lengths), 320))
    return signs * (np.arange(320) >= 320 - lengths[:, None])


def pack_wide(device, left, dtype, layout):
    if layout.startswith("bsr"):
        return bsr(device, left, int(layout[3:]), dtype)
    if layout in ("coo", "ordered"):
        return ordered(device, left, dtype)
    if layout == "ell":
        return ell(device, left, dtype)
    rows = csr(device, left, dtype)
    return replace(rows, common_rows=T.u32(8)) if layout == "stale" else rows


def verify_wide_product(matrix, rhs, expected):
    plan = krn.la.plan_matmul(matrix, rhs)
    direct = matrix @ rhs
    replay = plan()
    for result in (direct, replay):
        np.testing.assert_array_equal(result.numpy().astype(np.float64), expected)
    flip_sign(rhs)
    np.testing.assert_array_equal(plan().numpy().astype(np.float64), -expected)


@pytest.mark.hardware
@pytest.mark.parametrize("side", [2, 4])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(("host", "dtype"), [(np.float16, T.f16), (ml_dtypes.bfloat16, T.bf16), (np.float32, T.f32)])
def test_shared_block_fragments_recheck_columns(device, side, compact, host, dtype):
    if compact and (device.target.arch != "sm_120a" or dtype is T.f32):
        pytest.skip("requires compact matrix fragments")
    if device.target.arch not in ("sm_86", "sm_110a", "sm_120a", "apple_m4") or (
        dtype is not T.f16 and device.target.arch == "apple_m4"
    ):
        pytest.skip("requires a wide shared product schedule")
    rng = np.random.default_rng(181133)
    left = rng.choice([-1, 1], (32, 320)).astype(host)
    left[:, 260:] = 0
    width = 100 if compact else 1031 if dtype is T.f32 else 257
    right = rng.choice([-1, 1], (320, width)).astype(host)
    rows = bsr(device, left, side, dtype)
    rhs = krn.tensor(right, device=device)
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        plan = krn.la.plan_matmul(rows, rhs)
        for _ in range(4):
            np.testing.assert_array_equal((rows @ rhs).numpy(), left.astype(np.float64) @ right.astype(np.float64))
        advance_last_key(rows.indices)
        left[-side:, 260 : 260 + side] = left[-side:, 260 - side : 260]
        left[-side:, 260 - side : 260] = 0
        want = left.astype(np.float64) @ right.astype(np.float64)
        for result in (plan(), rows @ rhs):
            np.testing.assert_array_equal(result.numpy().astype(np.float64), want)
        fresh = bsr(device, left, side, dtype)
        result = fresh @ rhs
        np.testing.assert_array_equal(result.numpy().astype(np.float64), want)


@pytest.mark.hardware
@pytest.mark.parametrize("layout", ["shared", "ordered", "ell", "bsr2", "bsr4", "bsr8"])
@pytest.mark.parametrize(("host", "dtype"), [(np.float16, T.f16), (ml_dtypes.bfloat16, T.bf16)])
@pytest.mark.parametrize("tail", [False, True])
def test_paired_panels_recheck_both_groups(device, layout, host, dtype, tail):
    """Exercise two agreeing groups, two different groups and a live key change on replay."""
    units = device.adapter.limits.compute_units
    if device.target.arch not in ("sm_86", "sm_110a", "sm_120a") or not units:
        pytest.skip("requires the paired warp schedule with known capacity")
    rng = np.random.default_rng(24930)
    rows = 16 * units
    side = int(layout[3:]) if layout.startswith("bsr") else 1
    keys = 256 + side if tail else 256
    width = 4099
    left = rng.choice([-1, 1], (rows, 288)).astype(host)
    left[:, keys:] = 0
    left[8:16, keys : keys + 16] = left[8:16, :16]
    left[8:16, :16] = 0
    right = rng.choice([-1, 1], (288, width)).astype(host)
    matrix = pack_wide(device, left, dtype, layout)
    rhs = krn.tensor(right, device=device)
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        plan = krn.la.plan_matmul(matrix, rhs)
        direct = matrix @ rhs
        expected = left.astype(np.float64) @ right.astype(np.float64)
        np.testing.assert_array_equal(direct.numpy().astype(np.float64), expected)
        advance_last_key(matrix.column_indices if layout == "ordered" else matrix.indices)
        left[-side:, keys : keys + side] = left[-side:, keys - side : keys]
        left[-side:, keys - side : keys] = 0
        expected[-side:] = left[-side:].astype(np.float64) @ right.astype(np.float64)
        np.testing.assert_array_equal(plan().numpy().astype(np.float64), expected)
