from collections.abc import Iterator, Mapping

from ..errors import CaptureError
from ..frontend.atomic import OPERANDS, AtomicOp, default_scope
from .dtypes import I32, Dtype
from .ir import Atomic, Binary, Cast, Effect, Expr, Fn, Load, Math, Op, Store, Var
from .space import nested

CHANGES: Mapping[Op | Fn, AtomicOp] = {
    Fn.MAXIMUM: AtomicOp.MAX,
    Fn.MINIMUM: AtomicOp.MIN,
    Op.ADD: AtomicOp.ADD,
    Op.AND: AtomicOp.AND,
    Op.OR: AtomicOp.OR,
    Op.SUB: AtomicOp.SUB,
    Op.WADD: AtomicOp.ADD,
    Op.WSUB: AtomicOp.SUB,
    Op.XOR: AtomicOp.XOR,
}


def alike(op: AtomicOp) -> AtomicOp:
    """The operation that joins what several passes did by `op`: what they subtract is added up."""
    return AtomicOp.ADD if op is AtomicOp.SUB else op


def bare(node: Expr, dtype: Dtype = I32) -> Expr:
    """`node` without the conversions that keep all that a number of type `dtype` tells, or a place."""
    if not isinstance(node, Cast) or node.dtype.bits < dtype.bits or node.dtype.is_float != dtype.is_float:
        return node
    return node if node.operand.dtype.is_float and not dtype.is_float else bare(node.operand, dtype)


def changed(store: Store) -> tuple[AtomicOp, Load, Expr] | None:
    """How a store changes its element, that element as it reads it, and the term it changes it by.

    None where it stores something else, or where no single operation stands for the change."""
    place = store.tensor, store.index
    for op, side, term in _sides(store.value, store.tensor.type.dtype):
        if isinstance(side, Load) and (side.tensor, side.index) == place and side not in nested(term):
            return op, side, term
    return None


def combined(value: Expr, total: Var) -> AtomicOp | None:
    """The operation by which `value` is `total` and one more term, None where it is not."""
    sides = _sides(value, total.dtype)
    return next((alike(op) for op, side, term in sides if side == total and total not in nested(term)), None)


def joined(store: Store) -> Effect:
    """The update that `store` makes as one step that no other thread can come between."""
    found, dtype = changed(store), store.tensor.type.dtype
    if found is None or str(dtype) not in OPERANDS[found[0]]:
        raise CaptureError(
            store.span,
            f"several passes of a loop over `items` may change one element of `{'.'.join(store.tensor.path)}` at once, "
            f"and a device has no such step for {dtype}: change it in a loop of its own, or keep it in a wider type",
        )
    op, _, term = found
    given = term if term.type == dtype else Cast(dtype, term, span=store.span)
    scope = default_scope(store.tensor.space)
    return Effect(
        Atomic(dtype, op, store.tensor, store.index, given, None, scope=scope, span=store.span), span=store.span
    )


def _sides(value: Expr, dtype: Dtype) -> Iterator[tuple[AtomicOp, Expr, Expr]]:
    """The operation that makes `value`, a bare side of it and the other, either way round where it may."""
    match bare(value, dtype):
        case Math(fn=Fn.FMA, args=(one, two, side), type=kind, span=span):
            yield AtomicOp.ADD, bare(side, dtype), Binary(kind, Op.MUL, one, two, span=span)
        case Binary(op=sign, lhs=lhs, rhs=rhs) | Math(fn=sign, args=(lhs, rhs)) if sign in CHANGES:
            yield CHANGES[sign], bare(lhs, dtype), rhs
            if CHANGES[sign] is not AtomicOp.SUB:
                yield CHANGES[sign], bare(rhs, dtype), lhs
