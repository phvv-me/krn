"""The hyperbolic, pi-scaled and sincos functions agree with their closed forms on every device, at points where the
value is known

Each function is wired to the device's own library and called on inputs whose values are known in closed form: sinh and
cosh of 0.5 and 1, asinh of 1, acosh of 1 and 2, atanh of 0.5, sinpi and cospi of half, tanpi of a quarter and an
eighth, and sincos of a quarter. The references come from Python's math module, not from krn. A result is accepted
within four float32 spacings of its reference, or within an absolute 1e-7 where the reference is near zero and a spacing
would be tiny, as cospi of half is.

Milestone: 2
Topics: hyperbolic functions, pi-scaled functions, sincos pair, closed-form references, ULP tolerance
Needs: 217_numerics_run_the_hyperbolic_and_pi_scaled_functions
"""

import logging
import math

import numpy as np

import krn
from krn import items, kernel
from krn import math as kmath
from krn import types as T

log = logging.getLogger("221_numerics_hyperbolic_and_pi_scaled_at_closed_forms")

BOUND = 4.0  # float32 spacings
ABSOLUTE = 1e-7  # the floor for references near zero


@kernel
def closed_form_functions(
    x,
    y,
    z,
    t,
    sinh_out,
    cosh_out,
    asinh_out,
    acosh_out,
    atanh_out,
    sinpi_out,
    cospi_out,
    tanpi_out,
    sin_out,
    cos_out,
) -> None:
    for i in items(x):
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


def close(actual: np.ndarray, exact: list[float]) -> None:
    """Each actual value is within BOUND spacings of its exact value, or within ABSOLUTE of it."""
    reference = np.array(exact, np.float64)
    spacing = np.spacing(reference.astype(np.float32)).astype(np.float64)
    error = np.abs(actual.astype(np.float64) - reference)
    assert np.all((error <= BOUND * spacing) | (error <= ABSOLUTE)), (actual.tolist(), exact)


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        x = np.array([0.5, 1.0, 0.5, 0.25], np.float32)
        y = np.array([1.0, 2.0, 1.0, 1.0], np.float32)
        z = np.array([0.5, 0.5, -0.5, 0.0], np.float32)
        t = np.array([0.25, 0.25, 0.25, 0.125], np.float32)
        level = f"[device {device.target.arch}]"
        outs = [krn.zeros(4, dtype=T.f32) for _ in range(10)]
        inputs = [krn.tensor(array) for array in (x, y, z, t)]
        closed_form_functions(*inputs, *outs)
        sinh, cosh, asinh, acosh, atanh, sinpi, cospi, tanpi, sin, cos = (out.numpy() for out in outs)

        close(sinh, [math.sinh(v) for v in x.tolist()])
        close(cosh, [math.cosh(v) for v in x.tolist()])
        close(asinh, [math.asinh(v) for v in x.tolist()])
        close(acosh, [math.acosh(v) for v in y.tolist()])
        close(atanh, [math.atanh(v) for v in z.tolist()])
        close(sinpi, [math.sin(math.pi * v) for v in x.tolist()])
        close(cospi, [math.cos(math.pi * v) for v in x.tolist()])
        close(tanpi, [math.tan(math.pi * v) for v in t.tolist()])
        close(sin, [math.sin(v) for v in x.tolist()])
        close(cos, [math.cos(v) for v in x.tolist()])
        log.info(
            "%s sinh(0.5) = %.7f, cosh(1) = %.7f, asinh(1) = %.7f, acosh(2) = %.7f",
            level,
            sinh[0],
            cosh[1],
            asinh[1],
            acosh[1],
        )
        log.info(
            "%s sinpi(0.5) = %g, cospi(0.5) = %g, tanpi(0.25) = %g, sincos(0.5) = (%.7f, %.7f)",
            level,
            sinpi[0],
            cospi[0],
            tanpi[0],
            sin[0],
            cos[0],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
