import math as host_math
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import krn
from krn import la, math
from krn.la import Statistic, normalize, origin

EPS = 1e-5
SHAPES = ((37, 200), (5, 20000), (1001, 30))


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
