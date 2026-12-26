import numpy as np
import pytest

import krn
from krn import T, block, la
from krn.la.sparse import bsr, csr, ell


def test_dense_updates_add_to_the_lower_triangle_of_c_in_its_type(device):
    rng = np.random.default_rng(12)
    for n, k in ((1, 3), (5, 2), (300, 40), (1030, 64)):
        x = rng.integers(-3, 4, (n, k)).astype(np.float32)
        c = np.tril(rng.integers(-3, 4, (n, n))).astype(np.float32)
        want = np.tril(c) + np.tril(c, -1).T - x @ x.T
        np.testing.assert_array_equal(la.syrk(krn.tensor(x, device=device)).numpy(), x @ x.T)
        for kind in (np.float32, np.float16):
            rows, addend = (krn.tensor(each.astype(kind), device=device) for each in (x, c))
            result = la.syrk(rows, addend, alpha=-1.0, beta=1.0)
            assert result.numpy().dtype == kind
            np.testing.assert_array_equal(result.numpy(), want)
    with pytest.raises(ValueError, match="C of shape"):
        la.syrk(krn.tensor(x, device=device), krn.zeros((2, 2), device=device))
    with pytest.raises(TypeError, match="packed rows"):
        la.syrk(csr(device, x), alpha=2.0)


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
