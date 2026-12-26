"""Low-bit products against the rounded inputs they are defined on."""

from functools import partial

import numpy as np
import pytest

import krn
from krn import la
from krn.facts.targets import NV, Dtype
from krn.la.sparse import csr, ell
from krn.types import MXFP4, MXFP8, NVFP4

from ..helpers.scaled_codes import rounded


@pytest.mark.parametrize(("bits", "storage"), [(4, MXFP4), (8, MXFP8)])
def test_packed_integer_mx(device, bits, storage):
    rng = np.random.default_rng(13169)
    a = rng.normal(size=(23, 67)).astype(np.float32)
    a[0] = 0
    a[1, :32] = 0
    a[1, :8] = [6, 0.25, 0.75, 1.25, -1.75, -2.5, 3.5, -5]
    a[2, 32:64] = 448
    a[3, 32:64] = -448
    a[4, :32] = np.nextafter(np.float32(0.25), np.float32(0))
    upper = np.triu(rng.normal(size=(len(a), len(a))).astype(np.float32))
    add = upper.astype(np.float64) + np.triu(upper, 1).T
    upper[np.tril_indices(len(a), -1)] = np.nan
    c = krn.tensor(upper, device=device)
    for scaling in ("floor", "cover"):
        q = rounded(a, bits, scaling)
        expected = -0.5 * (q @ q.T) + 0.25 * add + 0.125 * np.eye(len(q))
        for x in (krn.tensor(a, device=device), csr(device, a)):
            actual = la.syrk(
                x,
                c,
                alpha=-0.5,
                beta=0.25,
                diagonal_shift=0.125,
                symmetry="upper",
                engine="integer",
                storage=storage,
                scaling=scaling,
            ).numpy()
            np.testing.assert_array_equal(actual, actual.T)
            np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=2e-6)


def test_cancellation_in_gram_reference(device):
    x = krn.tensor(np.array([[2**30, 1]], np.float32), device=device)
    c = krn.tensor(np.array([[2**60]], np.float32), device=device)
    with pytest.raises(ArithmeticError):
        la.syrk(x, c, beta=-1, compute=krn.T.f32, target_error=0)
    assert la.syrk(x, c, beta=-1, target_error=0).numpy()[0, 0] == 1


@pytest.mark.hardware
@pytest.mark.parametrize("storage", [MXFP4, NVFP4, MXFP8])
def test_scaled_snapshot_products(device, storage):
    from krn.errors import TargetError

    fmt = storage()
    bits = fmt.elem.bits
    dtype = Dtype.F8E4M3FN if bits == 8 else Dtype.F4E2M1
    form = device.target.matrix_scaled(dtype, dtype, fmt.scale, fmt.block[1])
    rng = np.random.default_rng(8764)
    a = rng.normal(0, 0.0625, (137, 2137)).astype(np.float32)
    b = rng.normal(0, 0.0625, (71, 2137)).astype(np.float32)
    a[:, 1::2] = 0
    b[:, 2::3] = 0
    a[0] = 0
    source = csr(device, a)
    pack = partial(la.ScaledRows.pack, storage=storage, scaling="cover")
    if not isinstance(device.target, NV) or form is None or form.tensor_memory or form.code_bits != bits:
        with pytest.raises(TargetError):
            pack(source)
        return
    qa, qb = (rounded(v, bits, "cover", block=fmt.block[1]) for v in (a, b))
    x = pack(source)
    y = pack(ell(device, b))
    for _ in range(80):
        la.syrk(x)
        x @ y.T
    gram = la.syrk(x)
    cross = x @ y.T
    np.testing.assert_allclose(gram.numpy(), qa @ qa.T, rtol=0, atol=1e-5)
    np.testing.assert_allclose(cross.numpy(), qa @ qb.T, rtol=0, atol=1e-5)
    np.testing.assert_array_equal((x @ x.T).numpy(), gram.numpy())
    np.testing.assert_array_equal((y @ x.T).numpy(), cross.numpy().T)
