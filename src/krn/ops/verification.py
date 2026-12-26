"""Reduce per-lane absolute errors without materializing the output again."""

from math import isfinite
from typing import TYPE_CHECKING

from .. import Matrix, T, cg, kernel, math, tracing
from .tensor_reduce import fold_rows

if TYPE_CHECKING:
    from ..debug import Explanation
    from ..runtime.api import Device


@kernel
def block_errors[F: T.fp](partials: Matrix[F], index: T.i64, before: F, after: F, refine: bool) -> None:
    """Every lane participates. Inactive lanes supply zero."""
    group = cg.this_thread_block()
    initial = group.reduce(before, cg.greater)
    if group.thread_rank() == 0:
        partials[0, index] = initial
    if refine:
        final = group.reduce(after, cg.greater)
        if group.thread_rank() == 0:
            partials[1, index] = final


class BlockErrors:
    """One maximum per block, plus a second maximum for calls that can refine."""

    def __init__(self, device: Device, blocks: int, dtype: type[T.f32] | type[T.f64], *, refine: bool):
        rows = 2 if refine else 1
        self.device = device
        self.partials = device._empty(dtype, rows, blocks) if blocks else None
        self.peaks = device._empty(dtype, rows) if blocks > 1 else None
        self.refine = refine

    def plan(self) -> tuple[Explanation | None, int]:
        """Report any further launches and total global scratch in bytes."""
        if self.partials is None:
            return None, 0
        rows, blocks = self.partials.shape
        size = rows * (8 if self.partials.dtype is T.f64 else 4)
        if self.peaks is None:
            return None, size
        reduction = fold_rows.explain(self.partials, self.peaks, op=math.amax)
        return reduction, (blocks + 1) * size + reduction.workspace_bytes

    def check(self, operation: str, reference: str, limit: float, start: int) -> None:
        """Read back the maxima and record the outcome before raising on failure."""
        initial = final = 0.0
        if self.partials is not None:
            values = self.partials
            if self.peaks is not None:
                fold_rows(values, self.peaks, op=math.amax)
                values = self.peaks
            errors = values.numpy().flat
            initial, final = float(errors[0]), float(errors[-1])
        check = tracing.Verification(reference=reference, limit=limit, initial=initial, final=final)
        if tracing.active():
            tracing.finish(
                start,
                "verification",
                operation,
                self.device.target.arch,
                "refined" if self.refine and isfinite(initial) and initial > limit else "checked",
                "returned" if check.passed else "failed",
                verification=check,
            )
        if not check.passed:
            raise ArithmeticError(f"{operation} max absolute error {final} exceeds {limit} against {reference}")
