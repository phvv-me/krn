"""A held library call reuses a compiled launch and its argument layout, never a result: every call computes its answer
from its inputs as they are at the call. An input written in place between two calls gives the new answer, and an input
of the same shape at another address gives its own."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import krn
from krn import Matrix, T, Tensor, Vector, items, kernel, la, math

CALLS = 6  # two calls record the work, the later ones replay it
ROWS, COLS, LENGTH = 4, 8, 64


@kernel
def rescale_rows(x: Matrix[T.f32]) -> None:
    for i, j in items(x):
        x[i, j] = x[i, j] * 2.0 - 0.5


@kernel
def rescale_vector(x: Vector[T.f32]) -> None:
    for i in items(x):
        x[i] = x[i] * 2.0 - 0.5


def _softmax(x: np.ndarray) -> np.ndarray:
    moved = np.exp(x - x.max(axis=1, keepdims=True))
    return moved / moved.sum(axis=1, keepdims=True)


def _layer_norm(x: np.ndarray) -> np.ndarray:
    moved = x - x.mean(axis=1, keepdims=True)
    return moved / np.sqrt((moved * moved).mean(axis=1, keepdims=True) + 1e-5)


CASES: dict[str, tuple[Callable[[Tensor], Tensor], Callable[[np.ndarray], np.ndarray], tuple[int, ...]]] = {
    "softmax": (la.softmax, _softmax, (ROWS, COLS)),
    "layer norm": (
        partial(la.normalize, axes=1, center=math.mean, scale=partial(math.rms, eps=1e-5)),
        _layer_norm,
        (ROWS, COLS),
    ),
    "sum": (lambda x: x.sum(axis=1), lambda x: x.sum(axis=1), (ROWS, COLS)),
    "cumsum": (lambda x: x.cumsum(axis=0), lambda x: np.cumsum(x, axis=0), (LENGTH,)),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_held_call_answers_from_its_inputs_as_they_are_at_each_call_on_every_device(case: str) -> None:
    call, want, shape = CASES[case]
    rng = np.random.default_rng(7)
    rescale = rescale_rows if len(shape) == 2 else rescale_vector
    for device in krn.devices():
        first, other = (rng.uniform(-1, 1, shape).astype(np.float32) for _ in range(2))
        x, y = krn.tensor(first, device=device), krn.tensor(other, device=device)
        got = [call(x) for _ in range(CALLS)][-1]
        np.testing.assert_allclose(got.numpy(), want(first), rtol=1e-5, atol=1e-5, err_msg=f"{case} on {device}")
        rescale(x)
        np.testing.assert_allclose(
            call(x).numpy(), want(first * 2 - 0.5), rtol=1e-5, atol=1e-5, err_msg=f"{case} written in place on {device}"
        )
        np.testing.assert_allclose(
            call(y).numpy(), want(other), rtol=1e-5, atol=1e-5, err_msg=f"{case} of another tensor on {device}"
        )
        np.testing.assert_allclose(
            call(x).numpy(), want(first * 2 - 0.5), rtol=1e-5, atol=1e-5, err_msg=f"{case} again on {device}"
        )
