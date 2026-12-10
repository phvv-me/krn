"""A held library call reuses a compiled launch and its argument layout, never a result: every call computes its answer
from its inputs as they are at the call. An input written in place between two calls gives the new answer, and an input
of the same shape at another address gives its own."""

import logging
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import krn
from krn import Matrix, T, Tensor, Vector, items, kernel, la, math

# the calls within which a held function holds a call and replays it: its first calls time its bodies, which spoils
# their recordings, and the calls after such two run unrecorded for 64 (`krn.lib.held`)
CALLS = 200
ROWS = 6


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


# each case's call, its NumPy reference and its shape, a shape of its own, so that its calls are held in its own loop
# and not answered by an earlier case's recording. The last three reduce a tensor a call made or a transposed view of
# one it was given, which a replay must view at the very tensor the call made
CASES: dict[str, tuple[Callable[[Tensor], Tensor], Callable[[np.ndarray], np.ndarray], tuple[int, ...]]] = {
    "softmax": (la.softmax, _softmax, (ROWS, 10)),
    "layer norm": (
        partial(la.normalize, axes=1, center=math.mean, scale=partial(math.rms, eps=1e-5)),
        _layer_norm,
        (ROWS, 11),
    ),
    "sum": (lambda x: x.sum(axis=1), lambda x: x.sum(axis=1), (ROWS, 12)),
    "cumsum": (lambda x: x.cumsum(axis=0), lambda x: np.cumsum(x, axis=0), (70,)),
    "sum keeping its axis of a softmax": (
        lambda x: la.softmax(x).sum(axis=1, keepdims=True),
        lambda x: _softmax(x).sum(axis=1, keepdims=True),
        (ROWS, 13),
    ),
    "sum keeping its axis of a sum": (
        lambda x: x.add(0.0).sum(axis=1, keepdims=True),
        lambda x: x.sum(axis=1, keepdims=True),
        (ROWS, 14),
    ),
    "mean of a transposed view": (lambda x: x.transpose(1, 0).mean(), lambda x: np.asarray(x.T.mean()), (ROWS, 15)),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_held_call_answers_from_its_inputs_as_they_are_at_each_call_on_every_device(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    call, want, shape = CASES[case]
    rng = np.random.default_rng(7)
    rescale = rescale_rows if len(shape) == 2 else rescale_vector
    for device in krn.devices():
        first, other = (rng.uniform(-1, 1, shape).astype(np.float32) for _ in range(2))
        x, y = krn.tensor(first, device=device), krn.tensor(other, device=device)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="krn.lib.held"):
            got = [call(x) for _ in range(CALLS)][-1]
        held = [record for record in caplog.records if record.name == "krn.lib.held"]
        assert held, f"no call of {case} was held on {device}, so no replay answered"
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
