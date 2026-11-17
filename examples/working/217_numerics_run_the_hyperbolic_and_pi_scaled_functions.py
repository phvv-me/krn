"""
The hyperbolic, pi-scaled and sine-cosine functions run on the device and stay within a few float32 spacings of float64

sinh, cosh, asinh, acosh and atanh, the pi-scaled sinpi, cospi and tanpi, and sincos are each compiled to the target's
own function, so a misspelled wiring fails at pipeline creation rather than linking quietly. Each function runs over
4096 seeded inputs in its domain, and its result is measured in float32 spacings against a float64 reference of the
same input. The bound is four spacings, the accuracy the item states for Metal's functions; the measured worst case is
logged beside it. sincos returns both values as a pair, so it is checked against sin and cos of the same input.

Milestone: 2
Topics: math functions, hyperbolic functions, pi-scaled functions, sincos, ULP accuracy
Needs: 205_numerics_measure_math_against_error_contracts
"""

import logging

import numpy as np

import krn
from krn import items, kernel
from krn import math as kmath
from krn import types as T

log = logging.getLogger("217_numerics_run_the_hyperbolic_and_pi_scaled_functions")
SEED = 0
COUNT = 4096
BOUND = 4.0  # float32 spacings, the accuracy the item states for Metal's functions


@kernel
def wired_functions(
    x: T.vf32,
    y: T.vf32,
    z: T.vf32,
    t: T.vf32,
    sinh_out: T.vf32,
    cosh_out: T.vf32,
    asinh_out: T.vf32,
    acosh_out: T.vf32,
    atanh_out: T.vf32,
    sinpi_out: T.vf32,
    cospi_out: T.vf32,
    tanpi_out: T.vf32,
    sin_out: T.vf32,
    cos_out: T.vf32,
) -> None:
    for i in items(x.shape[0]):
        sinh_out[i] = kmath.sinh(x[i])
        cosh_out[i] = kmath.cosh(x[i])
        asinh_out[i] = kmath.asinh(x[i])
        acosh_out[i] = kmath.acosh(y[i])
        atanh_out[i] = kmath.atanh(z[i])
        sinpi_out[i] = kmath.sinpi(x[i])
        cospi_out[i] = kmath.cospi(x[i])
        tanpi_out[i] = kmath.tanpi(t[i])
        pair = kmath.sincos(x[i])
        sin_out[i] = pair[0]
        cos_out[i] = pair[1]


def spacings(actual: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """The distance from `actual` to `exact` in float32 spacings at `exact`, the unit the item's bound is stated in."""
    return np.abs(actual.astype(np.float64) - exact) / np.spacing(exact.astype(np.float32)).astype(np.float64)


def main() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.uniform(-3.0, 3.0, COUNT).astype(np.float32)
    y = rng.uniform(1.0, 4.0, COUNT).astype(np.float32)
    z = rng.uniform(-0.9, 0.9, COUNT).astype(np.float32)
    t = rng.uniform(-0.45, 0.45, COUNT).astype(np.float32)
    log.info("seed %d, %d inputs per function, bound %g float32 spacings", SEED, COUNT, BOUND)
    for device in krn.devices():
        check(device, x, y, z, t)


def check(device: krn.host.Device, x: np.ndarray, y: np.ndarray, z: np.ndarray, t: np.ndarray) -> None:
    level = f"[device {device.target.arch}]"
    outs = [np.zeros(COUNT, np.float32) for _ in range(10)]
    wired_functions[device](x, y, z, t, *outs)
    sinh_out, cosh_out, asinh_out, acosh_out, atanh_out, sinpi_out, cospi_out, tanpi_out, sin_out, cos_out = outs
    references = {
        "sinh": (sinh_out, np.sinh(x.astype(np.float64))),
        "cosh": (cosh_out, np.cosh(x.astype(np.float64))),
        "asinh": (asinh_out, np.arcsinh(x.astype(np.float64))),
        "acosh": (acosh_out, np.arccosh(y.astype(np.float64))),
        "atanh": (atanh_out, np.arctanh(z.astype(np.float64))),
        "sinpi": (sinpi_out, np.sin(np.pi * x.astype(np.float64))),
        "cospi": (cospi_out, np.cos(np.pi * x.astype(np.float64))),
        "tanpi": (tanpi_out, np.tan(np.pi * t.astype(np.float64))),
        "sincos sin": (sin_out, np.sin(x.astype(np.float64))),
        "sincos cos": (cos_out, np.cos(x.astype(np.float64))),
    }
    for name, (actual, exact) in references.items():
        worst = float(spacings(actual, exact).max())
        assert worst <= BOUND, f"{name} is {worst:.2f} spacings from float64, above {BOUND}"
        log.info("%s %s: worst %.2f float32 spacings over %d inputs", level, name, worst, COUNT)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
