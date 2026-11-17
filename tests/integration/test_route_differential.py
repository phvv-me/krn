"""The same krn source through every route the registry lists, on the devices each route admits (X2).

Five kernels are written once: an affine map, an integer prefix sum, a float32 tile product, a float32 row sum, and an
int32 tile product of int32 operands. Each case runs them with `configure(backend=route.name)` on the
devices `Route.admits` accepts (the registry's answer, read from `routes()`, never a list kept here). A route that is
installed here but does not admit a device is not run on it: `configure` refuses that device by name, and the refusal
case asserts the name. A route whose package is absent skips by name with the registry's reason. A route that admits no
device listed here skips by name too, since the card round runs it.

Every result must equal the Python reference, exactly where the arithmetic is exact (the affine map, integer scans and
products, and float32 sums of integer values whose partial sums stay below 2**24), and within `float32_band` where
random float32 values round. Two devices or two routes agree when each lies within the band of the reference, so their
gap is at most twice the band. On this machine each device has one installed route (metal on apple_m4, cpu on neon),
so the route-to-route comparison has no second route and skips by name. The card round runs it, where the NVIDIA routes
overlap: sm_86 is built by all three.
"""

import itertools
from collections.abc import Callable

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, configure, empty, items, kernel, pipelined, zeros
from krn import types as T
from krn.backends import Route, routes
from krn.errors import TargetError
from krn.runtime.api import Device
from tests.helpers.named_refusals import checked

ROUTE_NAMES = tuple(route.name for route in routes())


@kernel
def affine_each(x: Vector[T.f32]):
    out = empty(x.shape, dtype=x.dtype)
    for i in items(x.shape[0]):
        out[i] = x[i] * 2.0 + 1.0
    return out


@kernel
def prefix_sum(x: Vector[T.i32]):
    out = empty(x.shape, dtype=x.dtype)
    for i in items(x.shape[0]):
        acc = T.i32(0)
        for k in range(i + 1):
            acc = acc + x[k]
        out[i] = acc
    return out


@kernel
def product(a: Matrix[T.f32], b: Matrix[T.f32]):
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[1], 8):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


@kernel
def integer_product(a: Matrix[T.i32], b: Matrix[T.i32]):
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(16, 16)
    acc = zeros(T.i32, 16, 16)
    for ks in pipelined(a.shape[1], 8):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


@kernel
def row_sum(x: Matrix[T.f32]):
    out = empty((x.shape[0],), dtype=x.dtype)
    for i in items(x.shape[0]):
        acc = T.f32(0.0)
        for j in range(x.shape[1]):
            acc = acc + x[i, j]
        out[i] = acc
    return out


def float32_band(terms: int, magnitude: np.ndarray) -> np.ndarray:
    """The bound on a float32 sum of `terms` terms whose absolute values add to `magnitude`, with u = 2**-24: Higham's
    recursive summation error is gamma_(terms - 1), at most terms * u while terms * (terms - 1) * u <= 1. A dot product
    also rounds each product, so it takes terms + 1: gamma_terms is at most (terms + 1) * u while
    terms * (terms + 1) * u <= 1 (Higham 2002, Theorems 3.1 and 4.2)."""
    return terms * 2.0**-24 * magnitude


def _tie(runs: list[tuple[Device, np.ndarray]], exact: np.ndarray, band: np.ndarray, label: str) -> None:
    """Each run within `band` of `exact` (a zero band means equal), and each pair of runs within twice the band."""
    for device, out in runs:
        error = np.abs(out.astype(np.float64) - exact)
        assert (error <= band).all(), f"{label} on {device.target.arch}: error {error.max():.3g}"
        checked(device)
    for (first, x), (second, y) in itertools.combinations(runs, 2):
        gap = np.abs(x.astype(np.float64) - y.astype(np.float64))
        assert (gap <= 2 * band).all(), (
            f"{label}: {first.target.arch} and {second.target.arch} differ by {gap.max():.3g}"
        )


def _affine(devices: list[Device], route: str | None) -> None:
    x = np.random.default_rng(301).standard_normal(257).astype(np.float32)
    want = x * np.float32(2.0) + np.float32(1.0)  # IEEE: the doubling is exact, the addition rounds once
    runs = [(device, affine_each[device](krn.tensor(x, device=device)).numpy()) for device in devices]
    _tie(runs, want.astype(np.float64), np.zeros(257), f"affine on {route or 'default'}")


def _prefix_sum(devices: list[Device], route: str | None) -> None:
    rng = np.random.default_rng(303)
    for n in (1, 17, 33, 257):
        values = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
        runs = [(device, prefix_sum[device](krn.tensor(values, device=device)).numpy()) for device in devices]
        want = np.cumsum(values, dtype=np.int32)  # two's complement wrap, as the device wraps
        _tie(runs, want.astype(np.float64), np.zeros(n), f"prefix sum of {n} on {route or 'default'}")


def _product_integers(devices: list[Device], route: str | None) -> None:
    rng = np.random.default_rng(305)
    for n in (1, 17, 33):
        a = rng.integers(-4, 5, (n, n)).astype(np.float32)
        b = rng.integers(-4, 5, (n, n)).astype(np.float32)
        runs = [
            (device, product[device](krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy())
            for device in devices
        ]
        exact = a.astype(np.float64) @ b.astype(np.float64)  # every partial sum is below 2**24: exact in float32
        _tie(runs, exact, np.zeros_like(exact), f"{n}x{n} integer product on {route or 'default'}")


def _product_normal(devices: list[Device], route: str | None) -> None:
    rng = np.random.default_rng(307)
    for k in (17, 33):
        a = rng.standard_normal((k, k)).astype(np.float32)
        b = rng.standard_normal((k, k)).astype(np.float32)
        runs = [
            (device, product[device](krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy())
            for device in devices
        ]
        exact = a.astype(np.float64) @ b.astype(np.float64)
        band = float32_band(k + 1, np.abs(a).astype(np.float64) @ np.abs(b).astype(np.float64))
        _tie(runs, exact, band, f"{k}x{k} float32 product on {route or 'default'}")


def _row_sum_integers(devices: list[Device], route: str | None) -> None:
    x = np.random.default_rng(309).integers(-4, 5, (17, 33)).astype(np.float32)
    runs = [(device, row_sum[device](krn.tensor(x, device=device)).numpy()) for device in devices]
    _tie(runs, x.astype(np.float64).sum(axis=1), np.zeros(17), f"row sums of integers on {route or 'default'}")


def _row_sum_normal(devices: list[Device], route: str | None) -> None:
    x = np.random.default_rng(311).standard_normal((17, 257)).astype(np.float32)
    exact = x.astype(np.float64).sum(axis=1)
    band = float32_band(257, np.abs(x).astype(np.float64).sum(axis=1))
    runs = [(device, row_sum[device](krn.tensor(x, device=device)).numpy()) for device in devices]
    _tie(runs, exact, band, f"row sums of 257 float32 values on {route or 'default'}")


CASES: dict[str, Callable[[list[Device], str | None], None]] = {
    "affine": _affine,
    "prefix_sum": _prefix_sum,
    "product_integers": _product_integers,
    "product_normal": _product_normal,
    "row_sum_integers": _row_sum_integers,
    "row_sum_normal": _row_sum_normal,
}


def _route(name: str) -> Route:
    return next(route for route in routes() if route.name == name)


def _admitted(route: Route) -> list[Device]:
    return [device for device in krn.devices() if route.admits(device.target)]


@pytest.mark.parametrize("case", tuple(CASES))
@pytest.mark.parametrize("name", ROUTE_NAMES)
def test_each_route_matches_numpy_on_the_devices_it_admits(name: str, case: str) -> None:
    route = _route(name)
    if (reason := route.backend.unavailable_reason()) is not None:
        pytest.skip(f"route {name} is not installed on this machine: {reason}")
    if not (devices := _admitted(route)):
        pytest.skip(f"route {name} admits no device listed on this machine: the card round runs it")
    with configure(backend=name):
        CASES[case](devices, name)


@pytest.mark.parametrize("name", ROUTE_NAMES)
def test_a_route_refuses_each_device_it_does_not_build_by_name(name: str) -> None:
    route = _route(name)
    for device in krn.devices():
        if route.admits(device.target):
            continue
        with configure(backend=name), pytest.raises(TargetError) as refused:
            affine_each[device](krn.tensor(np.ones(4, np.float32), device=device))
        message = str(refused.value)
        assert name in message and device.target.arch in message, message


@pytest.mark.parametrize("name", ROUTE_NAMES)
def test_an_integer_tile_product_runs_in_int32_under_each_route(name: str) -> None:
    route = _route(name)
    if (reason := route.backend.unavailable_reason()) is not None:
        pytest.skip(f"route {name} is not installed on this machine: {reason}")
    if not (devices := _admitted(route)):
        pytest.skip(f"route {name} admits no device listed on this machine: the card round runs it")
    for device in devices:
        for n in (1, 17, 33):
            operand = krn.tensor(np.ones((n, n), np.int32), device=device)
            with configure(backend=name):
                out = integer_product[device](operand, operand).numpy()
            np.testing.assert_array_equal(out, np.full((n, n), n, np.int32), err_msg=f"{name} {n} on {device}")


def test_two_installed_routes_of_one_device_agree_on_integer_valued_products() -> None:
    rng = np.random.default_rng(313)
    a = rng.integers(-4, 5, (33, 33)).astype(np.float32)
    b = rng.integers(-4, 5, (33, 33)).astype(np.float32)
    compared, held = 0, []
    for device in krn.devices():
        names = [route.name for route in routes() if route.admits(device.target) and route.available()]
        if len(names) < 2:
            held.append(f"{device.target.arch} has {len(names)} installed route ({', '.join(names) or 'none'})")
            continue
        compared += 1
        outs = []
        for name in names:
            with configure(backend=name):
                outs.append(product[device](krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy())
        for other in outs[1:]:
            np.testing.assert_array_equal(other, outs[0], err_msg=f"{names} on {device.target.arch}")
    if not compared:
        pytest.skip(
            "no device listed here has two installed routes, so the route-to-route comparison is held: "
            + "; ".join(held)
            + ". The card round runs it"
        )
