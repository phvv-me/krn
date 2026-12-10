"""A held library call reuses a compiled launch and its argument layout, never a result: every call computes its answer
from its inputs as they are at the call. An input written in place between two calls gives the new answer, and an input
of the same shape at another address gives its own."""

import logging
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import krn
from krn import Lib, Matrix, T, Tensor, Vector, configure, items, kernel, la, math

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


def _cumsum(x: Tensor) -> Tensor:
    return x.cumsum(axis=0)


# each case's call, its NumPy reference, its shape and the library settings it runs under. A shape is the case's own,
# so that its calls are held in its own loop and not answered by an earlier case's recording. The three after the
# cumsums reduce a tensor a call made or a transposed view of one it was given, which a replay must view at the very
# tensor the call made. `mode="vendor"` pins the vendor's body of a host function: CUDA-Python's device scan on an
# NVIDIA GPU, whose call krn holds, and MPSGraph's on an Apple one, whose call spoils a recording, so that it is held
# on an NVIDIA GPU alone
CASES: dict[str, tuple[Callable[[Tensor], Tensor], Callable[[np.ndarray], np.ndarray], tuple[int, ...], Lib]] = {
    "softmax": (la.softmax, _softmax, (ROWS, 10), Lib()),
    "layer norm": (
        partial(la.normalize, axes=1, center=math.mean, scale=partial(math.rms, eps=1e-5)),
        _layer_norm,
        (ROWS, 11),
        Lib(),
    ),
    "sum": (lambda x: x.sum(axis=1), lambda x: x.sum(axis=1), (ROWS, 12), Lib()),
    "cumsum": (_cumsum, partial(np.cumsum, axis=0), (70,), Lib()),
    "cumsum by the vendor's scan": (_cumsum, partial(np.cumsum, axis=0), (71,), Lib(mode="vendor")),
    "sum keeping its axis of a softmax": (
        lambda x: la.softmax(x).sum(axis=1, keepdims=True),
        lambda x: _softmax(x).sum(axis=1, keepdims=True),
        (ROWS, 13),
        Lib(),
    ),
    "sum keeping its axis of a sum": (
        lambda x: x.add(0.0).sum(axis=1, keepdims=True),
        lambda x: x.sum(axis=1, keepdims=True),
        (ROWS, 14),
        Lib(),
    ),
    "mean of a transposed view": (
        lambda x: x.transpose(1, 0).mean(),
        lambda x: np.asarray(x.T.mean()),
        (ROWS, 15),
        Lib(),
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_held_call_answers_from_its_inputs_as_they_are_at_each_call_on_every_device(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    call, want, shape, settings = CASES[case]
    rng = np.random.default_rng(7)
    rescale = rescale_rows if len(shape) == 2 else rescale_vector
    with configure(lib=settings):  # one context for every call: a held launch replays in the context it was made in
        for device in krn.devices():
            first, other = (rng.uniform(-1, 1, shape).astype(np.float32) for _ in range(2))
            x, y = krn.tensor(first, device=device), krn.tensor(other, device=device)
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="krn.lib.held"):
                got = [call(x) for _ in range(CALLS)][-1]
            held = [record for record in caplog.records if record.name == "krn.lib.held"]
            if settings.mode != "vendor" or device.target.vendor == "nv":
                assert held, f"no call of {case} was held on {device}, so no replay answered"
            np.testing.assert_allclose(got.numpy(), want(first), rtol=1e-5, atol=1e-5, err_msg=f"{case} on {device}")
            rescale(x)
            np.testing.assert_allclose(
                call(x).numpy(), want(first * 2 - 0.5), rtol=1e-5, atol=1e-5, err_msg=f"{case} in place on {device}"
            )
            np.testing.assert_allclose(
                call(y).numpy(), want(other), rtol=1e-5, atol=1e-5, err_msg=f"{case} of another tensor on {device}"
            )
            np.testing.assert_allclose(
                call(x).numpy(), want(first * 2 - 0.5), rtol=1e-5, atol=1e-5, err_msg=f"{case} again on {device}"
            )
