"""The confluent and Gauss hypergeometric functions on every device `krn.devices()` lists, each against scipy.special in
float64 over a seeded grid inside each function's stated domain. Each assertion is relative error at most rtol with an
absolute floor of 1e-6. Float32 runs wherever the target has a route; a target without one refuses the name by name,
which the test asserts."""

import numpy as np
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.profile import error_report


def launched(device, kernel_fn, name: str, *arrays: np.ndarray) -> bool:
    """Launch over the first array. True when it ran; False when the target refuses `name` by name, which is checked to
    name the feature and its way out. No numeric result is claimed for a refused name."""
    try:
        kernel_fn[device](*arrays, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return False
    return True


def within(actual: np.ndarray, expected: np.ndarray, label: str, rtol: float) -> None:
    """Each finite reference within `rtol` of its size, or 1e-6 absolutely; NaN exactly where the reference is NaN."""
    report = error_report(actual, expected, rtol=rtol, atol=1e-6, name=label)
    assert report.passed, report


@kernel
def hyp0f1_each(b: Vector[T.f32], z: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(b.shape[0]):
        out[i] = math.hyp0f1(b[i], z[i])


@kernel
def hyp1f1_each(a: Vector[T.f32], b: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.hyp1f1(a[i], b[i], x[i])


@kernel
def hyp2f1_each(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], z: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.hyp2f1(a[i], b[i], c[i], z[i])


@kernel
def hyperu_each(a: Vector[T.f32], b: Vector[T.f32], z: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.hyperu(a[i], b[i], z[i])


def test_hyperu_matches_scipy_inside_its_domain_on_every_device() -> None:
    rng = np.random.default_rng(231)
    a = np.concatenate([rng.uniform(0.5, 20.0, 2000), [0.5, 0.5, 20.0, 20.0, 1.0, 0.5, 20.0, 2.0]]).astype(np.float32)
    b = np.concatenate([rng.uniform(-2.0, 10.0, 2000), [-2.0, 10.0, -2.0, 10.0, 0.0, 10.0, -2.0, 1.0]]).astype(
        np.float32
    )
    z = np.concatenate([rng.uniform(0.25, 100.0, 2000), [0.25, 0.25, 100.0, 100.0, 1.0, 100.0, 0.25, 5.0]]).astype(
        np.float32
    )
    for device in krn.devices():
        out = np.zeros_like(z)
        if launched(device, hyperu_each, "hyperu", a, b, z, out):
            within(
                out,
                sp.hyperu(a.astype(np.float64), b.astype(np.float64), z.astype(np.float64)).astype(np.float32),
                "hyperu",
                rtol=1e-5,
            )


def test_hyp0f1_and_hyp1f1_match_scipy_on_every_device() -> None:
    rng = np.random.default_rng(201)
    b = rng.uniform(0.5, 10.0, 2000).astype(np.float32)
    z = rng.uniform(-8.0, 8.0, 2000).astype(np.float32)
    a = rng.uniform(0.2, 5.0, 2000).astype(np.float32)
    b2 = rng.uniform(0.5, 6.0, 2000).astype(np.float32)
    x = rng.uniform(-10.0, 10.0, 2000).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(z)
        if launched(device, hyp0f1_each, "hyp0f1", b, z, out):
            within(out, sp.hyp0f1(b.astype(np.float64), z.astype(np.float64)).astype(np.float32), "hyp0f1", rtol=1e-4)
        out = np.zeros_like(x)
        if launched(device, hyp1f1_each, "hyp1f1", a, b2, x, out):
            within(
                out,
                sp.hyp1f1(a.astype(np.float64), b2.astype(np.float64), x.astype(np.float64)).astype(np.float32),
                "hyp1f1",
                rtol=1e-4,
            )


def test_hyp2f1_matches_scipy_inside_its_domain_on_every_device() -> None:
    rng = np.random.default_rng(202)
    a = rng.uniform(0.2, 5.0, 2000).astype(np.float32)
    b = rng.uniform(0.5, 6.0, 2000).astype(np.float32)
    c = rng.uniform(0.5, 6.0, 2000).astype(np.float32)
    z = rng.uniform(-4.0, 0.9, 2000).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(z)
        if launched(device, hyp2f1_each, "hyp2f1", a, b, c, z, out):
            within(
                out,
                sp.hyp2f1(
                    a.astype(np.float64), b.astype(np.float64), c.astype(np.float64), z.astype(np.float64)
                ).astype(np.float32),
                "hyp2f1",
                rtol=2e-3,
            )
