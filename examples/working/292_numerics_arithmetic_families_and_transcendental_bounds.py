"""
An explicit arithmetic request is checked field by field, and transcendental functions stay within their bound

A request for a matrix product's arithmetic lists every field it sets, and a field the route does not state is reported
rather than assumed to match: an unset request accepts any realized record, and an explicit accumulator against an
unknown one is reported too. The log, sine and exponential of a float32 vector run with `method="precise"` on the device
and stay within four float32 spacings of a float64 reference over 4096 seeded inputs on both Mac devices. The default
exponential is the fastest version: on the Apple GPU it is Metal's fast exp, many spacings from the reference but within
2**-11 of the value, which the example checks too. A PORTABLE request for the default exp is refused by name on each
device: the Apple GPU's fast exp has no algorithm shared across targets, and the CPU's exp computes in f64, which the
request's float32 dtypes exclude. Not shown: the repeated-eigenvalue residual and Cholesky cases,
which need the residual comparison helpers and the solver operations, and the cuda-python libdevice row, which runs on
silo only.

Milestone: 2
Topics: arithmetic families, violated_by, unverifiable fields, precise and fast transcendental bounds, PORTABLE refusal
Needs: 217_numerics_run_the_hyperbolic_and_pi_scaled_functions
"""

import logging

import numpy as np

import krn
from krn import Portable, Reproducibility, block, kernel
from krn import types as T
from krn.compiler.arithmetic_spec import ArithmeticSpec, Family, Format
from krn.errors import TargetError

log = logging.getLogger("292_numerics_arithmetic_families_and_transcendental_bounds")

BOUND = 4.0  # float32 spacings, the accuracy the item states for the precise device functions
APPROX_BOUND = 2.0**-11  # relative, the accuracy krn states for a fast function
COUNT = 4096
SEED = 292


@kernel
def apply_log(x, out) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols].log(method="precise")


@kernel
def apply_sin(x, out) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols].sin(method="precise")


@kernel
def apply_exp(x, out) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols].exp(method="precise")


@kernel
def apply_exp_default(x, out) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols].exp()


def spacings(actual: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """The distance from `actual` to `exact` in float32 spacings at `exact`."""
    return np.abs(actual.astype(np.float64) - exact) / np.spacing(exact.astype(np.float32)).astype(np.float64)


def check_families() -> None:
    matrix = ArithmeticSpec(family=Family.MATRIX, accumulate=Format.F32, partial_storage=Format.F32)
    realized = ArithmeticSpec(family=Family.MATRIX, accumulate=Format.F32, partial_storage=Format.F16)
    assert matrix.violated_by(realized) == ("partial_storage",), matrix.violated_by(realized)
    assert ArithmeticSpec(family=Family.MATRIX).violated_by(realized) == (), "an unset request accepts any record"
    unknown = ArithmeticSpec(family=Family.MATRIX)
    assert set(matrix.violated_by(unknown)) == {"accumulate", "partial_storage"}, matrix.violated_by(unknown)
    log.info("[inspect] partial_storage f32 against f16 names that field; an unknown record is reported too")


def check_bounds(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        rng = np.random.default_rng(SEED)
        positive = rng.uniform(1e-3, 1e3, (COUNT // 16, 16)).astype(np.float32)
        signed = rng.uniform(-100.0, 100.0, (COUNT // 16, 16)).astype(np.float32)
        small = rng.uniform(-80.0, 80.0, (COUNT // 16, 16)).astype(np.float32)
        exact_exp = np.exp(small.astype(np.float64))
        cases = (
            ("log", apply_log, positive, np.log(positive.astype(np.float64))),
            ("sin", apply_sin, signed, np.sin(signed.astype(np.float64))),
            ("exp", apply_exp, small, exact_exp),
        )
        for name, function, inputs, exact in cases:
            out = np.zeros_like(inputs)
            function(inputs, out)
            worst = float(spacings(out, exact).max())
            assert worst <= BOUND, f"{name} is {worst:.2f} spacings from float64, above {BOUND}"
            log.info(
                '%s %s with method="precise": worst %.2f float32 spacings over %d inputs', level, name, worst, COUNT
            )
        out = np.zeros_like(small)
        apply_exp_default(small, out)
        relative = float((np.abs(out.astype(np.float64) - exact_exp) / exact_exp).max())
        assert relative <= APPROX_BOUND, (
            f"the default exp is {relative:.2e} relative to float64, above {APPROX_BOUND:.2e}"
        )
        log.info("%s exp with the default method: worst relative error %.2e, within 2**-11", level, relative)


def check_portable_refusal(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = np.ones((1, 16), np.float32)
        neon_only = Portable(targets=("neon",), dtypes=(T.f32,))
        try:
            with krn.configure(reproducibility=Reproducibility.PORTABLE, portable=neon_only):
                apply_exp_default(x, np.zeros_like(x))
        except TargetError as error:
            assert "is not available on neon" in str(error), str(error)
            log.info("%s a PORTABLE default exp is refused: %s", level, error)
        else:
            raise AssertionError(f"{level} a PORTABLE default exp was accepted")


def main() -> None:
    check_families()
    for device in krn.devices():
        check_bounds(device)
        check_portable_refusal(device)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
