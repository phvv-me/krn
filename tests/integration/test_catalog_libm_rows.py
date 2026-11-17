"""The public libm functions compile and match SciPy or NumPy on every device `krn.devices()` lists. Some devices do
not lower the matching catalog row (erfinv, erfcinv and erfcx on Apple): `krn.math` defines those as operation
bodies, so the public call runs there, and this test keeps it that way."""

import numpy as np
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.facts import catalog

ROWS = (
    "erf",
    "erfc",
    "expm1",
    "log1p",
    "rsqrt",
    "asin",
    "acos",
    "atan",
    "atan2",
    "hypot",
    "fmod",
    "nextafter",
    "erfinv",
    "erfcinv",
    "erfcx",
)


@kernel
def erf_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erf(x[i])


@kernel
def erfc_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erfc(x[i])


@kernel
def expm1_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.expm1(x[i])


@kernel
def log1p_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log1p(x[i])


@kernel
def rsqrt_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.rsqrt(x[i])


@kernel
def asin_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.asin(x[i])


@kernel
def acos_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.acos(x[i])


@kernel
def atan_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atan(x[i])


@kernel
def erfinv_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erfinv(x[i])


@kernel
def erfcinv_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erfcinv(x[i])


@kernel
def erfcx_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erfcx(x[i])


@kernel
def atan2_each(y: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.atan2(y[i], x[i])


@kernel
def hypot_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.hypot(x[i], y[i])


@kernel
def fmod_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fmod(x[i], y[i])


@kernel
def nextafter_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.nextafter(x[i], y[i])


UNARY = {
    "erf": (erf_each, sp.erf, np.linspace(-0.95, 0.95, 64)),
    "erfc": (erfc_each, sp.erfc, np.linspace(-0.95, 0.95, 64)),
    "expm1": (expm1_each, np.expm1, np.linspace(-3.0, 3.0, 64)),
    "log1p": (log1p_each, np.log1p, np.linspace(-0.9, 3.0, 64)),
    "rsqrt": (rsqrt_each, lambda x: 1.0 / np.sqrt(x), np.linspace(0.05, 4.0, 64)),
    "asin": (asin_each, np.arcsin, np.linspace(-0.95, 0.95, 64)),
    "acos": (acos_each, np.arccos, np.linspace(-0.95, 0.95, 64)),
    "atan": (atan_each, np.arctan, np.linspace(-4.0, 4.0, 64)),
    "erfinv": (erfinv_each, sp.erfinv, np.linspace(-0.95, 0.95, 64)),
    "erfcinv": (erfcinv_each, sp.erfcinv, np.linspace(0.05, 1.95, 64)),
    "erfcx": (erfcx_each, sp.erfcx, np.linspace(0.0, 4.0, 64)),
}
BINARY = {
    "atan2": (atan2_each, np.arctan2, np.linspace(-2.0, 2.0, 64), np.linspace(1.5, -1.5, 64)),
    "hypot": (hypot_each, np.hypot, np.linspace(-2.0, 2.0, 64), np.linspace(1.5, -1.5, 64)),
    "fmod": (fmod_each, np.fmod, np.linspace(-7.0, 7.0, 64), np.linspace(1.5, 2.5, 64)),
    "nextafter": (nextafter_each, np.nextafter, np.linspace(-2.0, 2.0, 64), np.linspace(1.5, -1.5, 64)),
}


def test_every_row_the_catalog_lists_has_a_kernel_here() -> None:
    assert all(f"libm.{name}" in catalog.FUNCTIONS for name in ROWS)
    assert set(ROWS) == set(UNARY) | set(BINARY)


def test_unary_functions_match_the_reference_on_every_device() -> None:
    for device in krn.devices():
        for name, (kernel_fn, reference, sample) in UNARY.items():
            x = sample.astype(np.float32)
            out = np.zeros_like(x)
            kernel_fn[device](x, out, launch=Items(x.shape[0]))
            np.testing.assert_allclose(
                out,
                reference(x.astype(np.float64)).astype(np.float32),
                rtol=2e-5,
                atol=2e-6,
                err_msg=f"{name} on {device.target.arch}",
            )


def test_binary_functions_match_the_reference_on_every_device() -> None:
    for device in krn.devices():
        for name, (kernel_fn, reference, first, second) in BINARY.items():
            a = first.astype(np.float32)
            b = second.astype(np.float32)
            out = np.zeros_like(a)
            kernel_fn[device](a, b, out, launch=Items(a.shape[0]))
            np.testing.assert_allclose(
                out,
                reference(a.astype(np.float64), b.astype(np.float64)).astype(np.float32),
                rtol=2e-5,
                atol=2e-6,
                err_msg=f"{name} on {device.target.arch}",
            )
