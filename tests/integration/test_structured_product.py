import numpy as np
import pytest

import krn
from krn.la.sparse import bsr, coo, csr, ell


def test_sparse_right_product() -> None:
    left = np.arange(12, dtype=np.float32).reshape(3, 4)
    right = np.diag(np.arange(1, 5, dtype=np.float32))
    for device in krn.devices():
        b = bsr(device, right, 2)
        for a in (krn.tensor(left, device=device), csr(device, left)):
            np.testing.assert_array_equal((a @ b).numpy(), left @ right)


@krn.kernel
def flip_sign[F: krn.T.fp](b: krn.Matrix[F]) -> None:
    for i, j in krn.items(b):
        b[i, j] = -b[i, j]


@pytest.mark.parametrize("width", [1, 7, 10, 16])
def test_narrow_product_schedule_matches_launch_grid(width):
    for device in krn.devices():
        check_narrow_product(width, device)


def check_narrow_product(width, device):
    rng = np.random.default_rng(136)
    left = rng.integers(-3, 4, size=(35, 256)).astype(np.float32)
    left[1:5] = 0
    left[5:15, 12:] = 0
    right = rng.integers(-2, 3, size=(256, width)).astype(np.float32)
    want = left.astype(np.float64) @ right
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        b = krn.tensor(right, device=device)
        matrices = (
            csr(device, left),
            ell(device, left),
            coo(device, left, ordered=True),
            bsr(device, left[:32], 8),
        )
        for a in matrices:
            plan = krn.la.plan_matmul(a, b)
            for result in (a @ b, plan()):
                np.testing.assert_array_equal(result.numpy(), want[: result.shape[0]])


@krn.kernel
def advance_last_key(indices: krn.Vector[krn.T.u32]) -> None:
    for i in krn.items(indices):
        if i == indices.shape[0] - 1:
            indices[i] += 1


@pytest.mark.parametrize("width", [100, 257, 260, 264])
@pytest.mark.parametrize("layout", ["csr", "ordered", "ell", "bsr2", "bsr4", "bsr8", "bsr16"])
def test_product_panel_follows_layout_and_width(layout: str, width: int):
    """Check zero and ragged rows, right-edge stores and live RHS buffers on both call paths."""
    rng = np.random.default_rng(912)
    left = rng.uniform(-1, 1, (64, 256)).astype(np.float32)
    left[:16] = 0
    left[19:29, 5:] = 0
    left[32:48, 32:192] = 0
    right = rng.uniform(-1, 1, (256, width)).astype(np.float32)
    want = left.astype(np.float64) @ right
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        for device in krn.devices():
            a, x = stored(device, left, layout), krn.tensor(right, device=device)
            plan = krn.la.plan_matmul(a, x)
            np.testing.assert_allclose((a @ x).numpy(), want, rtol=3e-5, atol=3e-5)
            flip_sign(x)
            for result in (plan(), a @ x):
                np.testing.assert_allclose(result.numpy(), -want, rtol=3e-5, atol=3e-5)


def stored(device, left, layout: str):
    """`left` in the layout a test id names."""
    if layout.startswith("bsr"):
        return bsr(device, left, int(layout[3:]))
    if layout == "ordered":
        return coo(device, left, ordered=True)
    return csr(device, left) if layout == "csr" else ell(device, left)
