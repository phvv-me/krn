import math as host_math
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import krn
from krn import kernel, la, math
from krn.la import Statistic, log_softmax, normalize, origin, softmax

EPS = 1e-5
SHAPES = ((37, 200), (5, 20000))


@kernel
def middle(x, axis, keepdims):
    """A user's center: halfway between the smallest and the largest value."""
    return (x.max(axis=axis, keepdims=keepdims) + x.min(axis=axis, keepdims=keepdims)) / 2


def _mean(wide: np.ndarray) -> np.ndarray:
    return wide.mean(1, keepdims=True)


def _l1(moved: np.ndarray) -> np.ndarray:
    return np.abs(moved).sum(1, keepdims=True)


def _rms(moved: np.ndarray) -> np.ndarray:
    return np.sqrt((moved * moved).mean(1, keepdims=True) + EPS)


type Reference = Callable[[np.ndarray], np.ndarray | int]

CASES: dict[str, tuple[Statistic, Statistic, Reference, Reference]] = {
    "layer norm": (math.mean, partial(math.rms, eps=EPS), _mean, _rms),
    "rms norm": (origin, partial(math.rms, eps=EPS), lambda wide: 0, _rms),
    "min-max": (
        math.amin,
        math.ptp,
        lambda wide: wide.min(1, keepdims=True),
        lambda moved: np.ptp(moved, 1, keepdims=True),
    ),
    "l1": (origin, partial(la.norm, ord=1), lambda wide: 0, _l1),
    "l2": (origin, la.norm, lambda wide: 0, lambda moved: np.sqrt((moved * moved).sum(1, keepdims=True))),
    "largest distance": (
        math.mean,
        partial(la.norm, ord=host_math.inf),
        _mean,
        lambda moved: np.abs(moved).max(1, keepdims=True),
    ),
    "mean magnitude": (origin, math.mean_abs, lambda wide: 0, lambda moved: np.abs(moved).mean(1, keepdims=True)),
    "from the maximum": (math.amax, partial(la.norm, ord=1), lambda wide: wide.max(1, keepdims=True), _l1),
}


@pytest.mark.parametrize("case", CASES)
def test_each_center_and_scale_equals_numpy_on_short_and_long_lines_on_every_device(case: str) -> None:
    center, scale, numpy_center, numpy_scale = CASES[case]
    for shape in SHAPES:
        x = np.random.default_rng(0).uniform(0.1, 2.0, shape).astype(np.float32)
        wide = x.astype(np.float64)
        moved = wide - numpy_center(wide)
        want = moved / numpy_scale(moved)
        for device in krn.devices():
            got = normalize(krn.tensor(x, device=device), center=center, scale=scale).numpy()
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6, err_msg=f"{shape} on {device}")


def test_the_softmax_and_the_log_softmax_equal_numpy_on_short_and_long_lines_on_every_device() -> None:
    for shape in SHAPES:
        wide = np.random.default_rng(1).standard_normal(shape)
        shifted = wide - wide.max(1, keepdims=True)
        log_total = np.log(np.exp(shifted).sum(1, keepdims=True))
        for device in krn.devices():
            held = krn.tensor(wide.astype(np.float32), device=device)
            np.testing.assert_allclose(softmax(held).numpy(), np.exp(shifted - log_total), rtol=1e-4, atol=1e-7)
            np.testing.assert_allclose(log_softmax(held).numpy(), shifted - log_total, rtol=1e-4, atol=1e-5)


def test_a_users_reduction_runs_on_a_short_line_on_every_device() -> None:
    x = np.random.default_rng(2).uniform(0.1, 2.0, SHAPES[0]).astype(np.float32)
    wide = x.astype(np.float64)
    want = wide - (wide.max(1, keepdims=True) + wide.min(1, keepdims=True)) / 2
    for device in krn.devices():
        got = normalize(krn.tensor(x, device=device), center=middle).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6, err_msg=f"{device}")


def test_a_long_line_refuses_a_reduction_with_no_chunk_form_and_the_magnitudes_about_the_mean() -> None:
    long = krn.tensor(np.ones(SHAPES[1], np.float32), device=next(krn.devices()))
    with pytest.raises(ValueError, match="`middle` has no chunk form"):
        normalize(long, center=middle)
    with pytest.raises(ValueError, match="magnitudes about the mean need the mean"):
        normalize(long, center=math.mean, scale=math.mean_abs)


AXES = {
    "batch normalization": ((3, 4, 5, 7), (0, 2, 3)),
    "batch normalization of long planes": ((2, 3, 20000), (0, 2)),
    "the features between the batch and the positions": ((3, 6, 4, 5), (1,)),
    "columns": ((40, 9), (0,)),
    "the whole tensor": ((3, 4, 5), (0, 1, 2)),
    "trailing axes by name": ((3, 4, 5, 7), (-2, -1)),
}


@pytest.mark.parametrize("case", AXES)
def test_lines_along_any_run_of_axes_equal_numpy_on_every_device(case: str) -> None:
    shape, axes = AXES[case]
    x = np.random.default_rng(3).uniform(-1.0, 1.0, shape).astype(np.float32)
    wide = x.astype(np.float64)
    moved = wide - wide.mean(axes, keepdims=True)
    want = moved / np.sqrt((moved * moved).mean(axes, keepdims=True) + EPS)
    for device in krn.devices():
        got = normalize(krn.tensor(x, device=device), axes, center=math.mean, scale=partial(math.rms, eps=EPS)).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6, err_msg=f"{shape} on {device}")


def test_a_users_reduction_runs_on_lines_along_a_middle_axis_on_every_device() -> None:
    x = np.random.default_rng(4).uniform(0.1, 2.0, (3, 6, 5)).astype(np.float32)
    wide = x.astype(np.float64)
    want = wide - (wide.max(1, keepdims=True) + wide.min(1, keepdims=True)) / 2
    for device in krn.devices():
        got = normalize(krn.tensor(x, device=device), (1,), center=middle).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6, err_msg=f"{device}")


def test_lines_along_axes_that_are_not_adjacent_runs_are_refused_by_name() -> None:
    held = krn.tensor(np.ones((2, 3, 4, 5), np.float32), device=next(krn.devices()))
    with pytest.raises(ValueError, match="axes of a line adjacent"):
        normalize(held, (0, 2))
