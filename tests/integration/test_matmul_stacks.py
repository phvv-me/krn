import ml_dtypes
import numpy as np
import pytest

import krn
from krn import T, lib
from krn.lib.lib_kernels import batched_matmul
from krn.lib.tiles import launches

LEAD, M, K, N = (2, 3), 5, 7, 4


@pytest.mark.hardware
def test_stacked_tiles_resume_across_launches() -> None:
    rng = np.random.default_rng(31)
    lhs = rng.normal(size=(3, 17, 3)).astype(np.float32)
    rhs = rng.normal(size=(3, 3, 19)).astype(np.float32)
    for device in krn.devices():
        left, right = (krn.tensor(array, device=device) for array in (lhs, rhs))
        out = krn.empty((3, 17, 19), dtype=T.f32, device=device)
        for first, grid in launches(12, (5, 1, 1)):
            batched_matmul(left, right, out, first, launch=grid)
        np.testing.assert_allclose(out.numpy(), lhs @ rhs, rtol=1e-5, atol=1e-5)


@pytest.mark.hardware
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_a_product_of_stacks_multiplies_matrix_by_matrix(dtype: type) -> None:
    rng = np.random.default_rng(20261129)
    a = rng.standard_normal((*LEAD, M, K)).astype(dtype)
    b = rng.standard_normal((*LEAD, K, N)).astype(dtype)
    b_held = np.ascontiguousarray(b.swapaxes(-1, -2))
    a_held = np.ascontiguousarray(a.swapaxes(-1, -2))
    want = a.astype(np.float64) @ b.astype(np.float64)
    for device in krn.devices():
        da, db = krn.tensor(a, device=device), krn.tensor(b, device=device)
        swapped = (0, 1, 3, 2)
        operands = {
            "dense": (da, db),
            "b held transposed": (da, krn.tensor(b_held, device=device).transpose(*swapped)),
            "a held transposed": (krn.tensor(a_held, device=device).transpose(*swapped), db),
        }
        for name, (left, right) in operands.items():
            out = krn.empty((*LEAD, M, N), dtype=T.f32, device=device)
            assert lib.matmul(left, right, out=out) is out
            np.testing.assert_allclose(out.numpy(), want, rtol=1e-5, atol=1e-5, err_msg=f"{name} on {device}")
        new = lib.matmul(da, db)
        assert new.dtype is da.dtype
        np.testing.assert_allclose(
            new.numpy().astype(np.float64), want.astype(dtype).astype(np.float64), rtol=1e-5, atol=1e-5
        )
        with pytest.raises(ValueError, match="the same leading axes"):
            lib.matmul(da, krn.tensor(b[0], device=device))


@pytest.mark.hardware
@pytest.mark.parametrize(("batches", "rows", "inner", "cols"), [(0, 5, 7, 4), (2, 0, 7, 4), (2, 5, 0, 4), (2, 5, 7, 0)])
def test_empty_stack_axes(batches: int, rows: int, inner: int, cols: int) -> None:
    for device in krn.devices():
        a = krn.empty((batches, rows, inner), dtype=T.f32, device=device)
        b = krn.empty((batches, inner, cols), dtype=T.f32, device=device)
        shape = (batches, rows, cols)
        out = krn.tensor(np.ones(shape, dtype=np.float32), device=device)
        assert lib.matmul(a, b, out=out) is out
        np.testing.assert_array_equal(out.numpy(), np.zeros(shape))


@pytest.mark.hardware
def test_matmul_rejects_wrong_input_and_output_shapes_before_dispatch() -> None:
    for device in krn.devices():
        left = krn.empty((M, K), dtype=T.f32, device=device)
        right = krn.empty((K, N), dtype=T.f32, device=device)
        wrong = krn.empty((M, N + 1), dtype=T.f32, device=device)
        for product in (lib.matmul, lib.plan_matmul):
            with pytest.raises(ValueError, match="output of shape"):
                product(left, right, out=wrong)
            with pytest.raises(ValueError, match="matching inner extents"):
                product(left, left)
        stacked_left = krn.empty((2, M, K), dtype=T.f32, device=device)
        stacked_right = krn.empty((2, K, N), dtype=T.f32, device=device)
        with pytest.raises(ValueError, match="output of shape"):
            lib.matmul(stacked_left, stacked_right, out=wrong)
