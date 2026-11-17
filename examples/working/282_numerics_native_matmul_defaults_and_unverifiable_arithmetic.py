"""
An omitted precision control is the routine's own arithmetic and warns about nothing, and an explicit arithmetic request
that the route cannot confirm is refused by name

A matrix product with no precision keyword runs in EXACT, the routine's own omitted-control arithmetic, and STRICT asks
for the full input precision and the accumulator the dtypes name; neither reduces precision, so neither warns. Only a
reduced mode such as TF32 warns, once per call site. The plan of a product reports a native guarantee and, where the
route does not state its arithmetic, leaves every effective field unknown. A request for an accumulator that this route
cannot confirm is refused with the field named, and never assumed satisfied. Not shown: the cuBLASLt routine map
(COMPUTE_32F against COMPUTE_32F_PEDANTIC), the NVIDIA environment variables that override it, and the effective record
they fill in, since those routes run only on silo.

Milestone: 2
Topics: omitted precision control, STRICT, PrecisionWarning, effective arithmetic, unverifiable requests
Needs: 620_dense_call_the_vendor_matmul_when_faster
"""

import logging
import warnings

import numpy as np

import krn
from krn import lib
from krn.compiler.arithmetic_spec import ArithmeticSpec, Family, Format
from krn.compiler.resolve import OperationRequirement
from krn.errors import PrecisionWarning, TargetError

log = logging.getLogger("282_numerics_native_matmul_defaults_and_unverifiable_arithmetic")


def product_warnings(x: krn.Matrix, precision: lib.Compute | None = None) -> tuple[list[str], krn.Tensor]:
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = lib.matmul(x, x) if precision is None else lib.matmul(x, x, precision=precision)
    return [item.category.__name__ for item in seen if issubclass(item.category, PrecisionWarning)], result


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    x: krn.Matrix = krn.tensor(np.full((8, 8), 1.0, np.float32), device=device)

    for precision in (lib.Compute.EXACT, lib.Compute.STRICT):
        flagged, result = product_warnings(x, precision)
        assert not flagged, flagged
        np.testing.assert_array_equal(result.numpy(), np.full((8, 8), 8.0, np.float32))
        log.info("%s %s is the routine's arithmetic and warns about nothing: 8.0", level, precision.name)

    default_flagged, _ = product_warnings(x)
    assert not default_flagged, default_flagged

    plan = lib.explain_matmul(x, x)
    assert plan.guarantee is krn.Reproducibility.NATIVE, plan
    assert plan.effective is not None, plan
    assert plan.effective.accumulate is None and plan.effective.environment is None, plan.effective
    log.info(
        "%s the plan runs %s with a %s guarantee and leaves its arithmetic unknown",
        level,
        plan.algorithm,
        plan.guarantee,
    )

    try:
        lib.explain_matmul(
            x,
            x,
            requirement=OperationRequirement(arithmetic=ArithmeticSpec(family=Family.MATRIX, accumulate=Format.F32)),
        )
    except TargetError as error:
        assert "accumulate" in str(error) and "does not confirm" in str(error), str(error)
        log.info("%s an accumulator the route cannot confirm is refused: %s", level, error)
    else:
        raise AssertionError("an unverifiable accumulator request was accepted")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
