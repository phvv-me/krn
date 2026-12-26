"""A kernel freezes the numerics of the scope it is captured in, and a contract that contradicts itself is refused

The contract of a kernel is a frozen record: `krn.configure` changes what a later capture sees, and the explanation
prints the contract that the kernel was captured with. Inside a REPEATABLE scope the contract row reads repeatable with
a pinned order, outside it native with a routine order, and both read no contraction. A contract that contradicts
itself is refused at validation with the fields named, a request for a fused multiply and add is refused, and an
operation that asks for less than its scope is refused by name. A launcher bound inside the scope repeats the scope's
bits after it, on rows whose magnitudes span eight decades. Not shown: the reduction record (input, accumulator, output
and order) that the native path should print in the numerics row, which the explanation does not print.

Milestone: 2
Topics: frozen contract, configure scopes, contract validation, contraction, resolve, explain numerics
Needs: 210_numerics_sum_rows_with_explicit_accumulators
"""

import logging

import numpy as np

import krn
from krn import Numerics, Reproducibility, block, kernel, zeros
from krn import types as T
from krn.compiler.contract import Contraction, NumericContract, ReductionOrder
from krn.compiler.resolve import OperationRequirement, resolve
from krn.errors import CaptureError, SettingError

log = logging.getLogger("257_numerics_freeze_the_contract_at_capture")


@kernel
def row_sum(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def contract_row(explanation) -> str:
    return next(value for name, value, _ in explanation.decisions if name == "contract")


def main() -> None:
    rng = np.random.default_rng(7)
    values = (rng.uniform(-1, 1, (300, 16)) * 10.0 ** rng.integers(-4, 5, (300, 16))).astype(np.float32)
    for device in krn.devices():
        level, x = f"[device {device.target.arch}]", krn.tensor(values, device=device)
        out, repeated = (zeros((300, 1), dtype=T.f32, device=device) for _ in range(2))
        with krn.configure(reproducibility=Reproducibility.REPEATABLE):
            inside = contract_row(row_sum.explain(x, out))
            pinned = device.launcher(row_sum).bind(x, out)
            row_sum(x, repeated)
        outside = contract_row(row_sum.explain(x, out))
        assert "repeatable" in inside and "pinned" in inside, inside
        assert "native" in outside and "routine" in outside and "contraction none" in outside, outside
        log.info("%s captured inside a REPEATABLE scope: %s", level, inside)
        log.info("%s captured outside it: %s", level, outside)

        pinned()
        np.testing.assert_array_equal(out.numpy(), repeated.numpy())
        log.info("%s a launcher bound inside the scope repeats its bits after it", level)

    NumericContract().validate()
    for contradiction in (
        NumericContract(reproducibility=Reproducibility.PORTABLE, reduction_order=ReductionOrder.ROUTINE),
        NumericContract(reproducibility=Reproducibility.REPEATABLE, reduction_order=ReductionOrder.ROUTINE),
    ):
        try:
            contradiction.validate()
        except CaptureError as error:
            assert "reduction_order" in str(error) and "routine" in str(error), str(error)
            log.info("[inspect] refused: %s", error)
        else:
            raise AssertionError(f"{contradiction} validated")

    try:
        NumericContract(contraction=Contraction.FUSED).validate()
    except CaptureError as error:
        assert "contraction=fused" in str(error), str(error)
        log.info("[inspect] a fused multiply and add is refused: %s", error)
    else:
        raise AssertionError("contraction=FUSED validated")

    repeatable = NumericContract.of(Numerics(reproducibility=Reproducibility.REPEATABLE))
    realized = resolve(repeatable, OperationRequirement(reproducibility=Reproducibility.PORTABLE))
    assert realized.guarantee is Reproducibility.PORTABLE, realized
    portable = NumericContract.of(Numerics(reproducibility=Reproducibility.PORTABLE))
    try:
        resolve(portable, OperationRequirement(reproducibility=Reproducibility.NATIVE))
    except SettingError as error:
        assert "native" in str(error) and "portable" in str(error), str(error)
        log.info("[inspect] a native request inside a portable scope is refused: %s", error)
    else:
        raise AssertionError("a native request inside a portable scope was accepted")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
