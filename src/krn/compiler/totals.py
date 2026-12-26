from collections.abc import Collection, Mapping, MutableMapping, Sequence
from dataclasses import replace
from itertools import count

from ..frontend.atomic import AtomicOp
from .dtypes import U1
from .flow import ItemLoop, assigned, expressions, rewritten
from .ir import (
    Assign,
    Atomic,
    Binary,
    Const,
    Effect,
    Expr,
    For,
    Load,
    Op,
    Reduce,
    Select,
    Stmt,
    TileLoad,
    Var,
    While,
)
from .space import nested
from .updates import alike
from .validity import children, walk

STEPS = {
    AtomicOp.ADD: Op.WADD,
    AtomicOp.MAX: Op.GT,
    AtomicOp.MIN: Op.LT,
    AtomicOp.OR: Op.OR,
    AtomicOp.SUB: Op.WSUB,
    AtomicOp.XOR: Op.XOR,
}


def totalled(body: Sequence[Stmt], loops: Mapping[Expr, ItemLoop], names: MutableMapping[str, Var]) -> tuple[Stmt, ...]:
    """`body` with the updates of one element by all passes of a loop over items made once by each thread.

    A device makes the updates of one element one after another: a sum of 1,000,000 elements into `out[0]` took 1,274 us
    on an RTX 5080 where the threads added each, and 161 us where each thread added its total (2026-12-25).

    names: the locals of the kernel, which gain the totals."""

    def kept(each: Stmt) -> tuple[Stmt, ...] | None:
        return _totalled(each, names) if isinstance(each, While) and each.items in loops else None

    return rewritten(body, kept)


def _is_flat(loop: While) -> bool:
    """Whether a pass is a few numbers, not a loop or a row, which a block of threads may share."""
    parts = (*walk(loop.body), *expressions(loop.body))
    return not any(isinstance(each, For | Reduce | TileLoad | While) for each in parts)


def _is_kept(update: Atomic, moving: Collection[str]) -> bool:
    """Whether every pass updates the same element, by an operation whose terms may join in any order.

    moving: the names that a pass assigns."""
    inside = [each for index in update.index for each in nested(index)]
    moves = any(isinstance(each, Load) or (isinstance(each, Var) and each.name in moving) for each in inside)
    return update.op in STEPS and not moves


def _start(update: Atomic) -> Expr:
    """What a thread's total holds before its first pass: 0, or for an extreme the element as it is then."""
    if update.op in (AtomicOp.MAX, AtomicOp.MIN):
        return Load(update.dtype, update.tensor, update.index, span=update.span)
    return Const(update.dtype, 0, span=update.span)


def _step(update: Atomic, total: Var) -> Expr:
    """`total` with what `update` changes its element by."""
    op, dtype, term, span = STEPS[update.op], update.dtype, update.value, update.span
    if op in (Op.GT, Op.LT):
        return Select(dtype, Binary(U1, op, term, total, span=span), term, total, span=span)
    plain = {Op.WADD: Op.ADD, Op.WSUB: Op.SUB}.get(op, op)
    return Binary(dtype, plain if dtype.is_float else op, total, term, span=span)


def _totalled(loop: While, names: MutableMapping[str, Var]) -> tuple[Stmt, ...]:
    """`loop` with each update of one element by all its passes kept by a thread and made once after it."""
    if not _is_flat(loop):
        return (loop,)
    moving = assigned(loop.body)
    roots = [
        child
        for each in walk(loop.body)
        if not (isinstance(each, Effect) and isinstance(each.value, Atomic))
        for child in children(each)
    ]
    held = {each.tensor.path for root in roots for each in nested(root) if isinstance(each, Atomic)}
    totals: dict[Atomic, Var] = {}

    def kept(each: Stmt) -> tuple[Stmt, ...] | None:
        update = each.value if isinstance(each, Effect) else None
        if not isinstance(update, Atomic) or update.tensor.path in held or not _is_kept(update, moving):
            return None
        joined = replace(update, op=alike(update.op), value=_start(update))
        if joined not in totals:
            name = next(name for number in count() if (name := f"total.{number}") not in names)
            totals[joined] = names[name] = Var(update.dtype, name, span=update.span)
        return (Assign(totals[joined], _step(update, totals[joined]), span=update.span),)

    body = rewritten(loop.body, kept)
    starts = [Assign(total, joined.value, span=loop.span) for joined, total in totals.items()]
    ends = [Effect(replace(joined, value=total), span=joined.span) for joined, total in totals.items()]
    return (*starts, replace(loop, body=body), *ends)
