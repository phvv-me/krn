"""The tile routes of NVIDIA, one tile-only kernel each, on every NVIDIA device `krn.devices()` lists: each route the
registry admits for that device's target runs the same kernel, and must agree with NumPy within the contract. The affine
case is exact: doubling is exact in float32 and the addition rounds once. The GEMM case is bounded by its float32 sum.

The route names and their admission come from the registry (`backends.routes()`, `Route.admits`), never from a list kept
here, so a route that builds only some targets runs only where it is admitted (CuTe admits sm_86 and sm_89). A route
whose package is not installed on this machine skips by name with the registry's reason; a route that is installed and
refuses by name fails its case. A machine without an NVIDIA device skips, which is not evidence: the card round runs
these cases.
"""

import numpy as np
import pytest

import krn
from krn import Matrix, Tiles, block, configure, kernel, pipelined, zeros
from krn import types as T
from krn.backends import Route, routes
from krn.runtime.host import Device

ROUTE_NAMES = tuple(route.name for route in routes())
TILE = 16


@kernel
def affine_tile(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = x[rows, cols] * 2.0 + 1.0


@kernel
def gemm_tile(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 16)  # the tile edge of TILE, written out: kernels read no module names
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


def _route(name: str) -> Route:
    return next(route for route in routes() if route.name == name)


def _nvidia_devices() -> list[Device]:
    return [device for device in krn.devices() if device.target.arch.startswith("sm_")]


def _devices_for(name: str) -> list[Device]:
    """The NVIDIA devices that route `name` admits, or a skip that names why the route cannot run here."""
    route = _route(name)
    devices = [device for device in _nvidia_devices() if route.admits(device.target)]
    if not devices:
        pytest.skip(f"route {name} admits no NVIDIA device on this machine: the card round runs this case")
    if (reason := route.backend.unavailable_reason()) is not None:
        pytest.skip(f"route {name} is not installed on this machine: {reason}")
    return devices


@pytest.mark.parametrize("name", ROUTE_NAMES)
def test_the_affine_tile_is_exact_on_every_admitted_nvidia_route(name: str) -> None:
    devices = _devices_for(name)
    x = np.random.default_rng(17).standard_normal((32, 32)).astype(np.float32)
    for device in devices:
        out = np.zeros_like(x)
        with configure(backend=name):
            affine_tile[device](x, out, launch=Tiles(x.shape, (8, 8)))
        np.testing.assert_array_equal(out, x * np.float32(2.0) + np.float32(1.0), err_msg=f"{name} on {device}")


@pytest.mark.parametrize("name", ROUTE_NAMES)
def test_the_gemm_tile_agrees_with_numpy_within_the_float32_bound_on_every_admitted_nvidia_route(name: str) -> None:
    devices = _devices_for(name)
    rng = np.random.default_rng(19)
    a = rng.standard_normal((64, 64)).astype(np.float32)
    b = rng.standard_normal((64, 64)).astype(np.float32)
    exact = a.astype(np.float64) @ b.astype(np.float64)
    bound = 64 * 2.0**-24 * (np.abs(a).astype(np.float64) @ np.abs(b).astype(np.float64))
    for device in devices:
        out = np.zeros_like(a)
        with configure(backend=name):
            gemm_tile[device](a, b, out, launch=Tiles(a.shape, (TILE, TILE)))
        assert (np.abs(out - exact) <= bound + 1e-30).all(), f"{name} on {device}"
