"""Cross entropy of rows of logits against integer targets, reading the logits once in float32: a block keeps a running
maximum and sum of exponentials over a piece of a row, then a block a row folds the pieces into the row's log-sum-exp
and takes off its target's logit. A block is as wide as the target runs its threads at once (`block_lanes`)."""

from typing import Literal, overload

from .. import Blocks, Matrix, Tensor, Vector, block, cg, empty, kernel, math
from .. import types as T

LANES = 512
BLOCKS = 2048  # blocks a pass aims at: few rows cut each row into pieces until it has them
STEP = 8192  # a piece is a multiple of these values, as `la` cuts long lines


def _pieces(rows: int, classes: int, lanes: int) -> int:
    """How many pieces each of `rows` rows of `classes` logits is cut into, for blocks of `lanes` threads."""
    aimed = max(1, min(BLOCKS // rows, classes // lanes))
    return -(-classes // (-(-classes // (aimed * STEP)) * STEP))


@kernel
def xent_peaks[E: T.fp](logits: Matrix[E], parts: Tensor[T.f32, T.L[3]], piece_length: int, lanes: int) -> None:
    """Each block's maximum and sum of exponentials about it over one piece of one row of `logits`."""
    group = cg.this_thread_block()
    row, piece, lane = block.index().x, block.index().y, block.thread_rank()
    top, total = -math.inf, 0.0
    for column in range(piece * piece_length + lane, min((piece + 1) * piece_length, logits.shape[1]), lanes):
        value = logits[row, column].to(T.f32)
        higher = max(top, value)
        total = total * math.exp(top - higher) + math.exp(value - higher)
        top = higher
    peak = group.reduce(top, cg.greater)
    total = group.reduce(total * math.exp(top - peak), cg.plus)
    if lane == 0:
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
    """Each row's loss and tallies from its pieces and its target.

    The loss is the log-sum-exp less the target's logit, 0 for an ignored row; the tallies are whether the row counts
    and whether its target lies outside the classes."""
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
    if lane == 0:
        target = targets[row]
        kept = target != ignore
        inside = (target >= 0) and (target < logits.shape[1])
        loss = peak + math.log(total) - logits[row, target if inside else 0].to(T.f32)
        losses[row] = loss if kept else 0.0
        tallies[row, 0] = 1 if kept else 0
        tallies[row, 1] = 1 if kept and not inside else 0


def _rows[E: T.fp](logits: Matrix[E], targets: Vector[T.i32], ignore: int) -> tuple[Vector[T.f32], Matrix[T.i32]]:
    """Each row's loss, and its tallies, two a row, in one pass over `logits`."""
    rows, classes = logits.shape
    if rows == 0:
        raise ValueError("cross_entropy of no rows: a loss needs at least one row of logits")
    device = logits.device
    lanes = device.target.block_lanes(LANES)
    parts = empty((rows, _pieces(rows, classes, lanes), 2), T.f32, device=device)
    losses, tallies = empty(rows, T.f32, device=device), empty((rows, 2), T.i32, device=device)
    xent_peaks(logits, parts, -(-classes // parts.shape[1]), lanes, launch=Blocks(rows, parts.shape[1], threads=lanes))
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
