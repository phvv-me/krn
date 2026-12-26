import numpy as np
import pytest

import krn
from krn import la
from krn.facts.targets import NV
from krn.la.sparse import N2M4, NM

M, K, N = 64, 256, 48


def reference_prune(dense: np.ndarray) -> np.ndarray:
    """Each group of four keeps its two largest magnitudes, ties to the earlier entry, and zeroes the other two."""
    pruned = np.zeros_like(dense)
    for row in range(dense.shape[0]):
        for start in range(0, dense.shape[1], 4):
            group = dense[row, start : start + 4]
            for position in sorted(sorted(range(4), key=lambda j: (-abs(group[j]), j))[:2]):
                pruned[row, start + position] = group[position]
    return pruned


def integers(seed: int, shape: tuple[int, int]) -> np.ndarray:
    return np.random.default_rng(seed).integers(-3, 4, size=shape).astype(np.float32)


def test_nm_prune_preserves_zero_fills_in_nan_groups() -> None:
    dense = np.ones((16, 32), dtype=np.float16)
    dense[0, :8] = [3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    sparse = NM.prune(krn.tensor(dense, device=krn.device()), N2M4)
    np.testing.assert_array_equal(sparse.to_dense()[0, :8], [3, 0, 0, 0, 0, 0, 0, 0])


def test_lib_spmm_runs_the_nm_row_on_the_default_nvidia_device_against_numpy() -> None:
    device = krn.device()
    if not (isinstance(device.target, NV) and device.target.sm >= 80):
        pytest.skip("the library row runs on the default device, which is not an NVIDIA sm_80 or newer device")
    dense, b = integers(61, (M, K)), integers(62, (K, N))
    a = NM.prune(krn.tensor(dense.astype(np.float16), device=device), N2M4)
    out = (a @ krn.tensor(b.astype(np.float16), device=device)).numpy()
    assert out.dtype == np.float32, "the 2:4 row writes f32 whatever its f16 operands"
    want = reference_prune(dense).astype(np.float64) @ b.astype(np.float64)
    np.testing.assert_array_equal(out, want.astype(np.float32), err_msg=f"la.spmm on {device.target.arch}")


def test_sparse_store_into_a_pair_aligned_dlpack_view() -> None:
    from typing import cast

    from krn._internals.il.llvm import sparse_mma
    from krn._internals.nv.buffer import DeviceBuffer
    from krn._internals.nv.runtime import CUDADevice, CUDATensor
    from krn.frontend.memory import SupportsDLPack

    devices = [d for d in krn.devices() if isinstance(d, CUDADevice) and isinstance(d.target, NV) and d.target.sm >= 80]
    if not devices:
        pytest.skip("no sparse NVIDIA device")
    tile = sparse_mma.Tiling(
        block_m=64,
        block_n=64,
        warps_m=2,
        warps_n=2,
        stage_steps=2,
        stages=2,
        fragments="ldmatrix",
        swizzle=True,
        coalesced=True,
    )
    token = sparse_mma.profile_tile.set(tile)
    try:
        for device in devices:
            left = np.tile(np.array([1, 0, -2, 0], dtype=np.float16), (128, 32))
            right = integers(54, (128, 128)).astype(np.float16)
            a = NM.from_dense(krn.tensor(left, device=device), N2M4)
            b = krn.tensor(right, device=device)
            base = krn.zeros(right.size + 4, dtype=b.dtype, device=device)
            assert isinstance(base, CUDATensor)
            device.sync()
            view = DeviceBuffer(address=base.pointer + 4, view=b.view, owner=base, device=device.ordinal)
            out = device._import_dlpack(cast(SupportsDLPack, view), b.dtype, write=True)
            assert out.pointer % 16 == 4
            with krn.configure(dispatch=krn.Dispatch(mode="ours")):
                plan = la.plan_matmul(a, b, out=cast(krn.Matrix, out))
                assert plan() is out
            device.sync()
            expected = (left.astype(np.float32) @ right.astype(np.float32)).astype(np.float16)
            np.testing.assert_array_equal(base.numpy(), np.pad(expected.ravel(), 2))
    finally:
        sparse_mma.profile_tile.reset(token)
