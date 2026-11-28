import numpy as np
import pytest

import krn
from krn import Matrix, T, block, kernel
from krn.backends import routes
from krn.errors import TargetError

TILE_BACKENDS = ("cutile", "cute")


@kernel
def exp_normalize_bounded(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 8)
    values = x[rows, cols]
    weights = values.exp()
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
