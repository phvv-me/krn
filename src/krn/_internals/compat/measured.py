"""Measured results: the device receipts of the hardware-gated tests, and how they become a cell's device runs.

A receipt is one case's record in `DIR/<machine>/<case>.json`. `read` gathers a directory's receipts, `failures` names
the device receipts that did not pass, and `attach` adds each passing device receipt as a run of the cell it names,
which `Support.at(scope)` reads as DEVICE_TESTED. A receipt that names a cell the analysis does not call native or
composed is an error: a measured mismatch never passes silently.
"""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from .model import Level, Matrix, Result, Run, Status
from .receipt import Receipt, loads


def read(directory: Path) -> list[Receipt]:
    """Every receipt under `directory/<machine>/`, in path order. A missing directory has none."""
    if not directory.is_dir():
        return []
    return [loads(path.read_text()) for path in sorted(directory.glob("*/*.json"))]


def failures(receipts: Iterable[Receipt]) -> list[Receipt]:
    """The device receipts whose result is not PASS: a run that disagreed, or did not run."""
    return [r for r in receipts if r.level is Level.DEVICE and r.result is not Result.PASS]


def attach(matrix: Matrix, receipts: Iterable[Receipt]) -> Matrix:
    """The matrix with each device receipt added as a run of every cell it exercised on its own target, which
    `Support.at` reads as DEVICE_TESTED. A receipt fills a cell only when it passed, printed no warning and lists the
    cell's feature in `exercised`; a noisy receipt fills nothing. The cell keeps its analysis level, so a compile never
    fills another scope. A device receipt that did not pass, or that names a cell that is missing or not native or
    composed, is an error."""
    device = [r for r in receipts if r.level is Level.DEVICE]
    if failed := failures(device):
        names = ", ".join(f"{r.scope.feature} on {r.scope.arch} ({r.scope.machine}): {r.result}" for r in failed)
        raise ValueError(f"measured runs did not match: {names}")
    cells = {feature: dict(row) for feature, row in matrix.cells.items()}
    for receipt in device:
        if receipt.warnings:
            continue
        if receipt.scope.feature not in receipt.exercised:
            raise ValueError(f"{receipt.scope.feature} on {receipt.scope.arch}: the run does not list it as exercised")
        target = receipt.scope.arch
        for feature in receipt.exercised:
            support = cells.get(feature, {}).get(target)
            if support is None:
                if feature == receipt.scope.feature:
                    raise ValueError(f"measured {feature} on {target} has no cell in the matrix")
                continue  # a name the run touched that the matrix does not hold names no cell
            if support.status not in (Status.NATIVE, Status.COMPOSED):
                raise ValueError(f"{feature} on {target} is {support.status}, yet a run matched it")
            run = Run(scope=replace(receipt.scope, feature=feature), tolerance=receipt.threshold)
            cells[feature][target] = replace(support, measured=tuple(dict.fromkeys((*support.measured, run))))
    return replace(matrix, cells=cells)
