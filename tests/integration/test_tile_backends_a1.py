"""A tile kernel with local values, a reduction and libm (`exp`) through the tile backends.

The kernel is the normalised exponential of each row, exp(x) / sum(exp(x)), without the usual max shift. The shift is
what makes the canonical softmax safe for any input, but its max reduction adds per-lane error records that the tile
printers refuse; so the inputs here are bounded to [-10, 10], where exp cannot overflow in float32 (at most 8 * e**10).
The name says so: this is the bounded form, not a general softmax.

On every NVIDIA device a tile backend admits (`Route.admits`, as test_cross_route_tiles uses), that backend (cuTile,
CuTe DSL) runs it and matches a NumPy float64 reference. A device a route does not admit is skipped for that route, and
the test skips when no device runs. On any other device the backend refuses by name: the test asserts the refusal.
"""

import numpy as np
import pytest

import krn
from krn import Matrix, T, block, kernel
from krn.backends import routes
from krn.errors import TargetError

TILE_BACKENDS = ("cutile", "cute")


@kernel
def exp_normalize_bounded(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 8)  # one row per block, and 8 columns are a whole row (no invalid lane)
    values = x[rows, cols]
    weights = values.exp()  # bounded inputs only: no max shift (see the module docstring)
    y[rows, cols] = weights / weights.sum(axis=1, keepdims=True)


def reference(x: np.ndarray) -> np.ndarray:
    exact = np.exp(x.astype(np.float64))
    return exact / exact.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("backend", TILE_BACKENDS)
def test_bounded_exp_normalize_runs_on_each_tile_backend(backend: str) -> None:
    route = next(route for route in routes() if route.name == backend)
    x = np.random.default_rng(7).uniform(-10.0, 10.0, (37, 8)).astype(np.float32)
    ran = False
    for device in krn.devices():
        with krn.configure(backend=backend, device=device.token):
            out = krn.empty(x.shape, dtype=T.f32, device=device)
            if device.target.vendor != "nv":
                refusal = f"backend '{backend}' is not available on {device.target.arch}"
                with pytest.raises(TargetError, match=refusal):
                    exp_normalize_bounded(krn.tensor(x, device=device), out)
                continue
            if not route.admits(device.target):
                continue
            if (reason := route.backend.unavailable_reason()) is not None:
                pytest.skip(f"route {backend} is not installed on this machine: {reason}")
            exp_normalize_bounded(krn.tensor(x, device=device), out)
            assert np.allclose(out.numpy(), reference(x), rtol=1e-5, atol=1e-7), (backend, device.target.arch)
            ran = True
    if not ran:
        pytest.skip(f"route {backend} admits no NVIDIA device on this machine: the card round runs this case")
