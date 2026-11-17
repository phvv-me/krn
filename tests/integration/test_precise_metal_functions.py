"""The precise functions Metal wires on Apple, run on every device `krn.devices()` lists: sinh, cosh, asinh, acosh and
atanh; sinpi, cospi and tanpi (sin, cos and tan of pi times x); and sincos as a pair. Each value is checked against
NumPy's float64 result of the same function. The tolerance, 2**-19 relative and 2**-22 absolute, is wider than the
2 to 4 float32 ulp measured on 1M samples, and a wrong Metal name fails here as a launch error rather than a value."""

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import math as kmath
from krn import types as T

HYPERBOLIC_GRID = np.linspace(-0.9, 0.9, 37, dtype=np.float32)
PI_GRID = np.linspace(-0.45, 0.45, 37, dtype=np.float32)


@kernel
def hyperbolic(
    x: Vector[T.f32],
    sh: Vector[T.f32],
    ch: Vector[T.f32],
    ash: Vector[T.f32],
    ach: Vector[T.f32],
    ath: Vector[T.f32],
) -> None:
    for i in items(x.shape[0]):
        sh[i] = kmath.sinh(x[i])
        ch[i] = kmath.cosh(x[i])
        ash[i] = kmath.asinh(x[i])
        ach[i] = kmath.acosh(1.0 + x[i] * x[i])
        ath[i] = kmath.atanh(x[i])


@kernel
def pi_scaled(
    x: Vector[T.f32],
    sp: Vector[T.f32],
    cp: Vector[T.f32],
    tp: Vector[T.f32],
    s: Vector[T.f32],
    c: Vector[T.f32],
) -> None:
    for i in items(x.shape[0]):
        sp[i] = kmath.sinpi(x[i])
        cp[i] = kmath.cospi(x[i])
        tp[i] = kmath.tanpi(x[i])
        sine, cosine = kmath.sincos(x[i])
        s[i] = sine
        c[i] = cosine


def test_hyperbolic_and_inverse_hyperbolic_functions_match_numpy_on_every_device() -> None:
    x = HYPERBOLIC_GRID
    wants = (np.sinh(x), np.cosh(x), np.arcsinh(x), np.arccosh(1.0 + x * x), np.arctanh(x))
    for device in krn.devices():
        outs = [np.zeros(x.size, np.float32) for _ in wants]
        hyperbolic[device](x, *outs)
        for name, got, want in zip(("sinh", "cosh", "asinh", "acosh", "atanh"), outs, wants, strict=True):
            np.testing.assert_allclose(
                got.astype(np.float64),
                want.astype(np.float64),
                rtol=2**-19,
                atol=2**-22,
                err_msg=f"{name} on {device.target.arch}",
            )


def test_pi_scaled_trigonometry_and_sincos_match_numpy_on_every_device() -> None:
    x = PI_GRID.astype(np.float64)
    wants = (np.sin(np.pi * x), np.cos(np.pi * x), np.tan(np.pi * x), np.sin(x), np.cos(x))
    for device in krn.devices():
        outs = [np.zeros(PI_GRID.size, np.float32) for _ in wants]
        pi_scaled[device](PI_GRID, *outs)
        for name, got, want in zip(("sinpi", "cospi", "tanpi", "sin", "cos"), outs, wants, strict=True):
            np.testing.assert_allclose(
                got.astype(np.float64), want, rtol=2**-19, atol=2**-22, err_msg=f"{name} on {device.target.arch}"
            )
