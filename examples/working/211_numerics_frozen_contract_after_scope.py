"""A launcher made inside a REPEATABLE scope keeps its REPEATABLE contract after the scope exits

The contract of a launcher is taken when the launcher is made, so `krn.configure` changes only what is made after it.
The explanation of the kernel reads `repeatable` and `pinned` inside the scope and `native` and `routine` outside it,
and the launcher made inside keeps the first reading after the scope exits. Its launch repeats the bits of the three
REPEATABLE launches made inside the scope. On the Mac, NATIVE and REPEATABLE plan the same routine for these rows, so
the bits agree here; the contract row is what tells the two apart.

Milestone: 2
Topics: frozen launcher contract, scoped reproducibility, bitwise comparison of native and repeatable sums
Needs: 215_numerics_request_reproducible_sums
"""

import logging

import numpy as np

import krn
from krn import Reproducibility, block, configure, kernel, zeros
from krn import types as T

log = logging.getLogger("211_numerics_frozen_contract_after_scope")


@kernel
def row_sum(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def mixed_rows() -> np.ndarray:
    """300 rows of 16 values whose magnitudes span eight decades, so the order of the adds decides the low bits."""
    rng = np.random.default_rng(7)
    return (rng.uniform(-1, 1, (300, 16)) * 10.0 ** rng.integers(-4, 5, (300, 16))).astype(np.float32)


def contract_row(explanation) -> str:
    return next(value for name, value, _ in explanation.decisions if name == "contract")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        rows = mixed_rows()
        level = f"[device {device.target.arch}]"
        out = np.zeros((300, 1), np.float32)
        with configure(reproducibility=Reproducibility.REPEATABLE):
            inside_contract = contract_row(row_sum.explain(rows, out))
            pinned = device.launcher(row_sum).bind(rows, out)
            inside = [np.zeros((300, 1), np.float32) for _ in range(3)]
            for repeat in inside:
                row_sum(rows, repeat)
        for repeat in inside[1:]:
            np.testing.assert_array_equal(repeat, inside[0])
        outside_contract = contract_row(row_sum.explain(rows, out))
        assert "repeatable" in inside_contract and "pinned" in inside_contract, inside_contract
        assert "native" in outside_contract and "routine" in outside_contract, outside_contract

        pinned()  # the bound launcher runs after the scope has exited
        np.testing.assert_array_equal(out, inside[0])
        log.info("%s inside REPEATABLE: %s", level, inside_contract)
        log.info("%s outside it: %s", level, outside_contract)
        log.info("%s the launcher made inside the scope runs under its contract and repeats its bits", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
