"""The versions of a math function, measured on every device against the error each states

A function such as `math.exp` has an approximate and a precise version, and `method=` picks one. "approx" is the
fastest form a device has within 2**-11 of the value, "precise" the slower one within a few units in the last place.
A call that names none takes the approximate version. Division, `recip`, `sqrt`, `sin`, `cos` and `tan` are precise
unless a call says otherwise. A device with no faster form, such as a CPU, runs the precise version either way.

`math.exp.bound(device.target, T.f32, "approx")` is the largest error of a version on a device, in units in the last
place of a float32, or None where nobody measured it. The example measures both versions of five functions against
float64 on seeded values and compares them with those bounds. Neither version raises a Python exception, and both
return the IEEE special values: zeros with their sign, infinities, and NaN for a domain error.

Milestone: 1
Topics: approximate and precise math, method keyword, IEEE special values, error contracts
Needs: 200_numerics_count_bits_and_use_scalar_math
"""

import logging

import numpy as np

import krn
from krn import Kernel, Matrix, Vector, items, kernel, math
from krn import types as T

log = logging.getLogger("205_numerics_measure_math_against_error_contracts")
SEED = 0
COUNT = 4000
METHODS = ("approx", "precise")
SPECIAL = np.array([-0.0, 0.0, np.inf, -np.inf, np.nan, -1000.0], np.float32)


@kernel
def versions(x: Vector[T.f32], out: Matrix[T.f32], fn: Kernel[..., T.f32]) -> None:
    """Row 0 is the approximate version of `fn`, row 1 the precise one and row 2 a call that names none."""
    for i in items(x):
        out[0, i] = fn(x[i], method="approx")
        out[1, i] = fn(x[i], method="precise")
        out[2, i] = fn(x[i])


def evaluate(name: str, x: np.ndarray) -> np.ndarray:
    """The three rows of `versions` for a function of `krn.math`, on the device in use."""
    out = np.zeros((3, x.size), np.float32)
    versions(x, out, fn=getattr(math, name))
    return out


def units(got: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """The error of each float32 against the float64 `exact`, in float32 spacings at `exact`."""
    return np.abs(got - exact) / np.spacing(np.abs(exact).astype(np.float32))


def main() -> None:
    rng = np.random.default_rng(SEED)
    wide = (2.0 ** rng.uniform(-60, 60, COUNT)).astype(np.float32)
    small = rng.uniform(-80, 80, COUNT).astype(np.float32)
    exact = {
        "exp": (small, np.exp(small.astype(np.float64))),
        "recip": (wide, 1.0 / wide.astype(np.float64)),
        "rsqrt": (wide, 1.0 / np.sqrt(wide.astype(np.float64))),
        "sqrt": (wide, np.sqrt(wide.astype(np.float64))),
        "tanh": (small, np.tanh(small.astype(np.float64))),
    }
    for device in krn.devices():
        with device:
            for name, (x, want) in exact.items():
                out = evaluate(name, x)
                for method, off in zip(METHODS, units(out[:2], want).max(axis=1), strict=True):
                    bound = getattr(math, name).bound(device.target, T.f32, method)
                    assert bound is None or off <= bound, (device.target.arch, name, method, off, bound)
                    log.info("[device %s] %s %s: %.2f units, states %s", device.target.arch, method, name, off, bound)
                default = getattr(math, name).default
                np.testing.assert_array_equal(out[2], out[METHODS.index(default)], name)
                approximate, precise, _ = evaluate(name, SPECIAL)
                np.testing.assert_array_equal(np.copysign(1, approximate), np.copysign(1, precise), name)
                np.testing.assert_array_equal(approximate, precise, name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
