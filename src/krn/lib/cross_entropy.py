"""Cross-entropy of float32 logits against integer class targets, from log-softmax, on a device.

Each row's loss is log(sum(exp(x))) minus the logit of its target, computed with the row maximum subtracted first. A row
whose target is `ignore_index` contributes nothing and is not counted. A target outside the classes of a row that is
not ignored is refused by name before the mean is formed, since its logit does not exist. `mean` divides the sum by the
counted rows, and a mean over no counted row raises ZeroDivisionError, as the roadmap's loss rule requires.
"""

from typing import Literal, overload

from krn import Items, Matrix, Tensor, Vector, grid, kernel, math
from krn import types as T


@kernel
def xent_rows(
    logits: Matrix[T.f32],
    targets: Vector[T.i32],
    ignore: T.i32,
    losses: Vector[T.f32],
    counted: Vector[T.i32],
    invalid: Vector[T.i32],
) -> None:
    n = grid.thread_rank()
    if n < logits.shape[0]:
        target = targets[n]
        kept = target != ignore
        in_range = (target >= 0) and (target < logits.shape[1])
        safe = target if in_range else 0
        top = logits[n, 0]
        for c in range(logits.shape[1]):
            top = math.max(top, logits[n, c])
        total = T.f32(0.0)
        for c in range(logits.shape[1]):
            total += math.exp(logits[n, c] - top)
        loss = math.log(total) + top - logits[n, safe]
        losses[n] = loss if kept else T.f32(0.0)
        counted[n] = T.i32(1) if kept else T.i32(0)
        invalid[n] = T.i32(1) if kept and not in_range else T.i32(0)


@overload
def cross_entropy(
    logits: Matrix[T.f32], targets: Vector[T.i32], *, ignore_index: int = -100, reduction: Literal["none"]
) -> Vector[T.f32]: ...
@overload
def cross_entropy(
    logits: Matrix[T.f32],
    targets: Vector[T.i32],
    *,
    ignore_index: int = -100,
    reduction: Literal["mean", "sum"] = "mean",
) -> Tensor[T.f32, T.L[0]]: ...
@overload
def cross_entropy(
    logits: Matrix[T.f32], targets: Vector[T.i32], *, ignore_index: int = -100, reduction: str
) -> Tensor[T.f32]: ...
def cross_entropy(
    logits: Matrix[T.f32], targets: Vector[T.i32], *, ignore_index: int = -100, reduction: str = "mean"
) -> Tensor[T.f32]:
    """The cross-entropy of each row of `logits` against its target, reduced by `reduction`: `mean` over the counted
    rows, `sum`, or `none` for one loss per row, with the loss of an ignored row 0. A target outside the classes of a
    row that is not ignored raises ValueError, and a mean over no counted row raises ZeroDivisionError."""
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"cross_entropy reduction must be 'mean', 'sum' or 'none', not {reduction!r}")
    rows = logits.shape[0]
    if rows == 0:
        raise ValueError("cross_entropy of no rows: a loss needs at least one row of logits")
    device = logits.device
    losses = device._empty(T.f32, rows)
    counted = device._empty(T.i32, rows)
    invalid = device._empty(T.i32, rows)
    xent_rows[device](logits, targets, ignore_index, losses, counted, invalid, launch=Items(rows))
    bad = int(invalid.sum().numpy())
    if bad:
        raise ValueError(f"cross_entropy has {bad} target(s) outside the {logits.shape[1]} classes and not ignored")
    if reduction == "none":
        return losses
    total = losses.sum()
    if reduction == "sum":
        return total
    count = int(counted.sum().numpy())
    if count == 0:
        raise ZeroDivisionError("cross_entropy mean over no counted row: every target is ignored")
    return total / count
