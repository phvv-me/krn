import numpy as np
import pytest

import krn
from krn import T, block, la
from krn.la.sparse import bsr, csr, ell


def test_corrected_inputs_and_checked_precision():
    a = np.array([[1.03125, -1.0], [0.25, 0.0]], np.float32)
    for device in krn.devices():
        with device:
            for x in (krn.tensor(a, device=device), csr(device, a)):
                with pytest.raises(ArithmeticError):
                    la.syrk(x, compute=T.f8e4m3fn, target_error=1e-5)
                result = la.syrk(x, compute=T.f8e4m3fn, correction=T.f8e4m3fn, target_error=1e-5)
                np.testing.assert_array_equal(result.numpy(), a @ a.T)
                bad = krn.tensor(np.full_like(a, np.nan), device=device)
                np.testing.assert_array_equal(la.syrk(x, bad).numpy(), a @ a.T)
                np.testing.assert_array_equal(la.syrk(bad, alpha=0.0, diagonal_shift=2.0).numpy(), 2 * np.eye(2))
                with pytest.raises(ArithmeticError):
                    la.syrk(bad, target_error=0)
                with pytest.raises(ValueError):
                    la.syrk(x, beta=1.0)
                with pytest.raises(ValueError):
                    la.syrk(x, target_error=float("nan"))


@krn.kernel
def _move_key(indices: T.vu32, slot: int) -> None:
    if block.thread_rank() == 0:
        indices[slot] = T.u32(23)


@krn.kernel
def _change_block(indices: T.vu32, slot: int, key: int) -> None:
    if block.thread_rank() == 0:
        indices[slot] = T.u32(key)


@pytest.mark.parametrize("side", [2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [T.f32, T.f16, T.bf16])
def test_bsr_gram_rechecks_live_blocks(device, side, dtype):
    if device.target.arch not in ("sm_86", "sm_120a"):
        pytest.skip("requires inline blocked warp products")
    n = 528 if side == 16 else 520
    x = np.zeros((n, 128), np.float32)
    rng = np.random.default_rng(7399)
    for start in (0, 64):
        x[:, start : start + 16] = rng.integers(1, 5, (n, 16))
    packed = bsr(device, x, side, dtype)
    for _ in range(80):
        la.syrk(packed)
    for changed in (False, True):
        if changed:
            _change_block(packed.indices, 16 // side - 1, 32 // side, launch=krn.Blocks(1, threads=32))
            x[:side, 32 : 32 + side] = x[:side, 16 - side : 16]
            x[:side, 16 - side : 16] = 0
        np.testing.assert_array_equal(la.syrk(packed).numpy(), x.astype(np.float64) @ x.T)

    x[:16] = 0
    x[:16, :16] = 1
    packed = bsr(device, x, side, dtype)
    np.testing.assert_array_equal(la.syrk(packed).numpy(), x.astype(np.float64) @ x.T)


@pytest.mark.parametrize("dtype,n", [(T.f16, 520), (T.f32, 520), (T.f32, 2040), (T.f32, 2048)])
def test_ell_replay_reads_changed_keys(device, dtype, n):
    if device.target.arch not in ("sm_86", "sm_120a"):
        pytest.skip("requires inline ELL warp products")
    x = np.zeros((n, 32), np.float32)
    x[:, :16] = 1
    rows = ell(device, x, dtype)
    for _ in range(80):
        la.syrk(rows)
    np.testing.assert_array_equal(la.syrk(rows).numpy(), x @ x.T)
    _move_key(rows.indices, 15 * len(x) + 7, launch=krn.Blocks(1, threads=32))
    x[7, 15], x[7, 23] = 0, 1
    np.testing.assert_array_equal(la.syrk(rows).numpy(), x.astype(np.float64) @ x.T)
