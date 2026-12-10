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
from krn.lang.nv import cccl, cudnn
from krn.lib.candidates import Declined
from krn.lib.convolution import Conv

# the calls within which a held function holds a call and replays it: its first calls time its bodies, which spoils
# their recordings, and the calls after such two run unrecorded for 64 (`krn.lib.held`)
CALLS = 200
ROWS = 6
IMAGES, CHANNELS, FILTERS, TAPS = 2, 4, 6, 3
WEIGHTS = np.random.default_rng(3).uniform(-1, 1, (FILTERS, CHANNELS, TAPS)).astype(np.float32)


@kernel
def rescale_images(x: Tensor[T.f32, T.L[3]]) -> None:
    for i, j, k in items(x):
        x[i, j, k] = x[i, j, k] * 2.0 - 0.5


@kernel
def rescale_rows(x: Matrix[T.f32]) -> None:
    for i, j in items(x):
        x[i, j] = x[i, j] * 2.0 - 0.5


@kernel
def rescale_vector(x: Vector[T.f32]) -> None:
    for i in items(x):
        x[i] = x[i] * 2.0 - 0.5


RESCALES = {1: rescale_vector, 2: rescale_rows, 3: rescale_images}


def _softmax(x: np.ndarray) -> np.ndarray:
    moved = np.exp(x - x.max(axis=1, keepdims=True))
    return moved / moved.sum(axis=1, keepdims=True)


def _layer_norm(x: np.ndarray, axes: tuple[int, ...] = (1,)) -> np.ndarray:
    moved = x - x.mean(axis=axes, keepdims=True)
    return moved / np.sqrt((moved * moved).mean(axis=axes, keepdims=True) + 1e-5)


def _cumsum(x: Tensor) -> Tensor:
    return x.cumsum(axis=0)


def _convolve(x: Tensor) -> Tensor:
    """The convolution of `x` by `WEIGHTS`, padded by one, the filter uploaded anew at each call."""
    return Conv(padding=1)(x, krn.tensor(WEIGHTS, device=x.device))


def _convolution(x: np.ndarray) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (0, 0), (1, 1))), TAPS, axis=2)
    return np.einsum("nclk,fck->nfl", windows.astype(np.float64), WEIGHTS)


# each case's call, its NumPy reference, its shape and the library settings it runs under. A shape is the case's own,
# so that its calls are held in its own loop and not answered by an earlier case's recording. The three after the
# cumsums reduce a tensor a call made or a transposed view of one it was given, which a replay must view at the very
# tensor the call made. `mode="vendor"` pins the vendor's body of a host function: CUDA-Python's device scan and cuDNN's
# convolution on an NVIDIA GPU, whose calls krn holds, and MPSGraph's on an Apple one, whose calls spoil a recording, so
# that they are held on an NVIDIA GPU alone; `mode="ours"` pins krn's own kernels. The cases of three axes, and the
# cumsum of a vector, view their operands for the launches alone, which a replay passes as the tensors they view
CASES: dict[str, tuple[Callable[[Tensor], Tensor], Callable[[np.ndarray], np.ndarray], tuple[int, ...], Lib]] = {
    "softmax": (la.softmax, _softmax, (ROWS, 10), Lib()),
    "layer norm": (
        partial(la.normalize, axes=1, center=math.mean, scale=partial(math.rms, eps=1e-5)),
        _layer_norm,
        (ROWS, 11),
        Lib(),
    ),
    "layer norm over two of three axes": (
        partial(la.normalize, axes=2, center=math.mean, scale=partial(math.rms, eps=1e-5)),
        partial(_layer_norm, axes=(1, 2)),
        (IMAGES, CHANNELS, 16),
        Lib(),
    ),
    "sum": (lambda x: x.sum(axis=1), lambda x: x.sum(axis=1), (ROWS, 12), Lib()),
    "sum keeping its axis": (
        lambda x: x.sum(axis=1, keepdims=True),
        lambda x: x.sum(axis=1, keepdims=True),
        (ROWS, 16),
        Lib(),
    ),
    "sum along the middle of three axes": (
        lambda x: x.sum(axis=1),
        lambda x: x.sum(axis=1),
        (IMAGES, CHANNELS, 17),
        Lib(),
    ),
    "sum along the last of three axes": (
        lambda x: x.sum(axis=2),
        lambda x: x.sum(axis=2),
        (IMAGES, CHANNELS, 18),
        Lib(),
    ),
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
    "convolution by krn's kernels": (_convolve, _convolution, (IMAGES, CHANNELS, 64), Lib(mode="ours")),
    "convolution by the vendor's": (_convolve, _convolution, (IMAGES, CHANNELS, 65), Lib(mode="vendor")),
}
# whether the vendor library a case pins on an NVIDIA GPU takes its tensor there: where the environment lacks the
# library's wheel, every body the pin leaves declines, and so does the call
VENDOR_TAKES: dict[str, Callable[[Tensor], bool]] = {
    "cumsum by the vendor's scan": cccl.takes,
    "convolution by the vendor's": cudnn.takes,
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_held_call_answers_from_its_inputs_as_they_are_at_each_call_on_every_device(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    call, want, shape, settings = CASES[case]
    rng = np.random.default_rng(7)
    rescale = RESCALES[len(shape)]
    with configure(lib=settings):  # one context for every call: a held launch replays in the context it was made in
        for device in krn.devices():
            first, other = (rng.uniform(-1, 1, shape).astype(np.float32) for _ in range(2))
            x, y = krn.tensor(first, device=device), krn.tensor(other, device=device)
            if device.target.vendor == "nv" and case in VENDOR_TAKES and not VENDOR_TAKES[case](x):
                with pytest.raises(Declined):
                    call(x)
                continue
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
