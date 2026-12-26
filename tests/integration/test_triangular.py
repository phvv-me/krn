import numpy as np
import pytest

import krn
from krn import la


def definite(rng: np.random.Generator, n: int, *stack: int) -> np.ndarray:
    """Symmetric positive definite matrices of a condition near 10."""
    x = rng.standard_normal((*stack, n, n + 8)).astype(np.float32)
    return x @ np.swapaxes(x, -1, -2) / np.float32(n) + np.eye(n, dtype=np.float32)


def test_a_factor_and_its_two_solves_give_back_the_matrix_and_the_solution_on_every_device() -> None:
    rng = np.random.default_rng(11)
    eps = float(np.finfo(np.float32).eps)
    for device in krn.devices():
        for n, *stack in ((1,), (7,), (64, 3), (65,), (129, 2), (200, 90), (500,)):
            a, b = definite(rng, n, *stack), rng.standard_normal((*stack, n, 3)).astype(np.float32)
            hidden = np.where(np.tri(n, dtype=bool), a, np.float32("nan"))
            lower = la.cholesky(krn.tensor(hidden, device=device))
            factor = lower.numpy().astype(np.float64)
            assert not np.triu(factor, 1).any()
            assert np.linalg.norm(factor @ np.swapaxes(factor, -1, -2) - a) <= 2 * n * eps * np.linalg.norm(a)
            half = la.solve_triangular(lower, krn.tensor(b, device=device))
            assert np.linalg.norm(factor @ half.numpy() - b) <= 8 * n * eps * np.linalg.norm(b)
            x = la.solve_triangular(lower, half, transpose=True).numpy()
            assert np.linalg.norm(a @ x - b) <= 40 * n * eps * np.linalg.norm(b)


def test_a_matrix_that_is_not_positive_definite_names_its_pivot_and_the_device_goes_on() -> None:
    rng = np.random.default_rng(13)
    for device in krn.devices():
        for n, pivot in ((9, 3), (300, 200)):
            a = definite(rng, n)
            broken = a.copy()
            broken[pivot - 1, pivot - 1] = -1
            with pytest.raises(ValueError, match=rf"its pivot {pivot} is not positive"):
                la.cholesky(krn.tensor(broken, device=device)).numpy()
            assert np.isfinite(la.cholesky(krn.tensor(a, device=device)).numpy()).all()


def test_shapes_and_types_that_have_no_factor_are_refused_before_a_launch() -> None:
    device = next(iter(krn.devices()))
    square = krn.tensor(np.eye(4, dtype=np.float32), device=device)
    with pytest.raises(ValueError, match="square"):
        la.cholesky(krn.tensor(np.ones((3, 4), np.float32), device=device))
    with pytest.raises(TypeError, match="f32 or f64"):
        la.cholesky(krn.tensor(np.eye(4, dtype=np.float16), device=device))
    with pytest.raises(ValueError, match="right-hand sides"):
        la.solve_triangular(square, krn.tensor(np.ones((5, 2), np.float32), device=device))
