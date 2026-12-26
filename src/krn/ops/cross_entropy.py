"""Cross entropy of rows of logits against integer targets, reading the logits once in float32.

A block keeps a running maximum and sum of exponentials over a row, or over a piece of a long one. The pieces of a row
then meet in a block of their own, which takes the target's logit off the row's log-sum-exp."""

from typing import Literal, overload

from .. import Blocks, Matrix, Tensor, Vector, block, cg, empty, kernel, math
from .. import types as T
from .._internals.il.row_walk import RowWalk
from ..compiler.dtypes import from_sketch


@kernel
def _peak[E: T.fp](logits: Matrix[E], row: T.u32, first: T.u32, last: T.u32, lanes: int) -> tuple[T.f32, T.f32]:
    """The maximum of `row` from column `first` to `last`, and the sum of the exponentials about it."""
    group = cg.this_thread_block()
    top, total = T.f32(-math.inf), T.f32(0)
    for column in range(first + block.thread_rank(), last, lanes):
        value = logits[row, column].to(T.f32)
        higher = max(top, value)
        total = total * math.exp(top - higher) + math.exp(value - higher)
        top = higher
    peak = group.reduce(top, cg.greater)
    return peak, group.reduce(total * math.exp(top - peak), cg.plus)


@kernel
def _scored[E: T.fp](
    logits: Matrix[E],
    row: T.u32,
    spread: T.f32,
    targets: Vector[T.i32],
    ignore: T.i32,
    losses: Vector[T.f32],
    tallies: Matrix[T.i32],
) -> None:
    """Write a row's loss and tallies from `spread`, its log-sum-exp.

    The loss is `spread` less the target's logit, 0 for an ignored row; the tallies are whether the row counts and
    whether its target lies outside the classes."""
    if block.thread_rank() == 0:
        target = targets[row]
        kept = target != ignore
        inside = (target >= 0) and (target < logits.shape[1])
        losses[row] = spread - logits[row, target if inside else 0].to(T.f32) if kept else 0.0
        tallies[row, 0] = 1 if kept else 0
        tallies[row, 1] = 1 if kept and not inside else 0


@kernel
def xent_whole[E: T.fp](
    logits: Matrix[E],
    targets: Vector[T.i32],
    ignore: T.i32,
    losses: Vector[T.f32],
    tallies: Matrix[T.i32],
    lanes: int,
) -> None:
    """Each row's loss and tallies, a block a row."""
    row = block.index().x
    peak, total = _peak(logits, row, 0, logits.shape[1], lanes)
    _scored(logits, row, peak + math.log(total), targets, ignore, losses, tallies)


@kernel
def xent_peaks[E: T.fp](logits: Matrix[E], parts: Tensor[T.f32, T.L[3]], piece_length: int, lanes: int) -> None:
    """Each block's maximum and sum of exponentials about it over one piece of one row of `logits`."""
    row, piece = block.index().x, block.index().y
    last = min((piece + 1) * piece_length, logits.shape[1])
    peak, total = _peak(logits, row, piece * piece_length, last, lanes)
    if block.thread_rank() == 0:
        parts[row, piece, 0] = peak
        parts[row, piece, 1] = total


@kernel
def xent_rows[E: T.fp](
    logits: Matrix[E],
    parts: Tensor[T.f32, T.L[3]],
    targets: Vector[T.i32],
    ignore: T.i32,
    losses: Vector[T.f32],
    tallies: Matrix[T.i32],
    lanes: int,
) -> None:
    """Each row's loss and tallies from its pieces and its target."""
    group = cg.this_thread_block()
    row, lane = block.index().x, block.thread_rank()
    peak = -math.inf
    for piece in range(lane, parts.shape[1], lanes):
        peak = max(peak, parts[row, piece, 0])
    peak = group.reduce(peak, cg.greater)
    total = 0.0
    for piece in range(lane, parts.shape[1], lanes):
        total += parts[row, piece, 1] * math.exp(parts[row, piece, 0] - peak)
    total = group.reduce(total, cg.plus)
    _scored(logits, row, peak + math.log(total), targets, ignore, losses, tallies)


def _rows[E: T.fp](logits: Matrix[E], targets: Vector[T.i32], ignore: int) -> tuple[Vector[T.f32], Matrix[T.i32]]:
    """Each row's loss, and its tallies, two a row, in one pass over `logits`."""
    rows, classes = logits.shape
    if rows == 0:
        raise ValueError("cross_entropy of no rows: a loss needs at least one row of logits")
    device, moved = logits.device, classes * from_sketch(logits.dtype).bits // 8
    lanes, pieces = RowWalk(moved=moved, computed=5 * classes, added=1).cut(device.target, rows, classes)
    losses, tallies = empty(rows, T.f32, device=device), empty((rows, 2), T.i32, device=device)
    if pieces == 1:
        xent_whole(logits, targets, ignore, losses, tallies, lanes, launch=Blocks(rows, threads=lanes))
        return losses, tallies
    parts = empty((rows, pieces, 2), T.f32, device=device)
    xent_peaks(logits, parts, -(-classes // pieces), lanes, launch=Blocks(rows, pieces, threads=lanes))
    xent_rows(logits, parts, targets, ignore, losses, tallies, lanes, launch=Blocks(rows, threads=lanes))
    return losses, tallies


@overload
def cross_entropy[E: T.fp](
    logits: Matrix[E], targets: Vector[T.i32], *, ignore_index: int = -100, reduction: Literal["none"]
) -> Vector[T.f32]: ...
@overload
def cross_entropy[E: T.fp](
    logits: Matrix[E],
    targets: Vector[T.i32],
    *,
    ignore_index: int = -100,
    reduction: Literal["mean", "sum"] = "mean",
) -> Tensor[T.f32, T.L[0]]: ...
@overload
def cross_entropy[E: T.fp](
    logits: Matrix[E], targets: Vector[T.i32], *, ignore_index: int = -100, reduction: str
) -> Tensor[T.f32]: ...
def cross_entropy[E: T.fp](
    logits: Matrix[E], targets: Vector[T.i32], *, ignore_index: int = -100, reduction: str = "mean"
) -> Tensor[T.f32]:
    """Each row's cross-entropy against its target, reduced by `reduction`.

    The losses are float32 for every float type of the logits. `reduction` takes the `mean` over the counted rows, the
    `sum`, or `none`, one loss a row; an ignored row's loss is 0."""
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"cross_entropy reduction must be 'mean', 'sum' or 'none', not {reduction!r}")
    losses, tallies = _rows(logits, targets, ignore_index)
    counted, bad = tallies.sum(axis=0).numpy().tolist()
    if bad:
        raise ValueError(f"cross_entropy has {bad} target(s) outside the {logits.shape[1]} classes and not ignored")
    if reduction == "none":
        return losses
    if reduction == "mean" and counted == 0:
        raise ZeroDivisionError("cross_entropy mean over no counted row: every target is ignored")
    total = losses.sum()
    return total / counted if reduction == "mean" else total
