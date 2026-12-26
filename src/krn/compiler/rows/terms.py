"""What the expressions of a pass hold, and what they are where a part of them is known."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from operator import is_

from ..dtypes import PY_INT, U1, Dtype
from ..fold import fold
from ..ir import (
    Atomic,
    Binary,
    Cast,
    Const,
    Expr,
    Load,
    Op,
    Select,
    Store,
    TensorRef,
    TileLoad,
    TileType,
    Truncate,
    Unary,
    Var,
    mapped,
)
from ..validity import children
from .constants import DEEPEST

OPPOSITES = {Op.EQ: Op.NE, Op.GE: Op.LT, Op.GT: Op.LE, Op.LE: Op.GT, Op.LT: Op.GE, Op.NE: Op.EQ}

type Place = Var | Load


class Facts:
    """How deep expressions go and what they read, worked out once for each node that they share."""

    def __init__(self) -> None:
        self.found: dict[int, tuple[Expr, int, frozenset[Place | TensorRef]]] = {}

    def _of(self, value: Expr) -> tuple[int, frozenset[Place | TensorRef]]:
        """The steps to the furthest operand of `value`, and the places and the tensors that it reads."""
        pending = [value]
        while pending:
            node = pending[-1]
            if missing := [each for each in children(node) if id(each) not in self.found]:
                pending += missing
                continue
            pending.pop()
            inner = [self.found[id(each)] for each in children(node)]
            own = {node} if isinstance(node, Var | Load) else set()
            own |= {node.tensor} if isinstance(node, Atomic | Load | TileLoad) else set()
            depth = max((1 + deep for _, deep, _ in inner), default=0)
            self.found[id(node)] = node, depth, frozenset(own).union(*(read for *_, read in inner))
        return self.found[id(value)][1:]

    def is_deep(self, *values: Expr) -> bool:
        """Whether an operand of `values` lies `DEEPEST` steps or more inside them."""
        return any(self._of(each)[0] >= DEEPEST for each in values)

    def read(self, *values: Expr) -> frozenset[Place | TensorRef]:
        """The locals, the elements and the tensors that `values` read."""
        return frozenset[Place | TensorRef]().union(*(self._of(each)[1] for each in values))


def as_type(dtype: Dtype, value: Expr) -> Expr:
    """`value` in the element type `dtype`."""
    if value.dtype == dtype:
        return value
    if isinstance(value, Const):
        return Const(dtype, float(value.value) if dtype.is_float else int(value.value), span=value.span)
    whole = all(each.is_int or each == PY_INT for each in (dtype, value.dtype))
    made = Truncate if whole else Cast
    return made(TileType(dtype, value.shape) if value.shape else dtype, value, span=value.span)


def conjuncts(value: Expr) -> list[Expr]:
    """The conditions that `value` joins by `and`, in their order."""
    match value:
        case Binary(op=Op.LAND, lhs=lhs, rhs=rhs):
            return [*conjuncts(lhs), *conjuncts(rhs)]
    return [value]


def element(access: Load | Store) -> Load:
    """The element that `access` reads or stores, in the type that arithmetic takes it in."""
    return Load(access.tensor.type.dtype.widened, access.tensor, access.index, span=access.span)


def negated(value: Expr) -> Expr:
    """Whether `value` does not hold."""
    match value:
        case Unary(op=Op.NOT, operand=operand):
            return operand
        case Const(value=held):
            return Const(U1, not held, span=value.span)
        case Binary(op=op, lhs=lhs) if op in OPPOSITES and not lhs.dtype.is_float:
            return replace(value, op=OPPOSITES[op])
    return Unary(U1, Op.NOT, value, span=value.span)


def nodes(*values: Expr, without: Expr | None = None) -> list[Expr]:
    """Every node of `values` once, except those that only `without` holds."""
    found: dict[int, Expr] = {}
    pending = [*values]
    while pending:
        if id(value := pending.pop()) not in found:
            found[id(value)] = value
            pending += () if value is without else children(value)
    return [*found.values()]


def rewrite(rule: Callable[[Expr], Expr | None]) -> Callable[[Expr], Expr]:
    """A step that puts what `rule` gives for a node in its place, and takes a shared node once.

    A node with nothing to replace in it stays the same object."""
    done: dict[int, tuple[Expr, Expr]] = {}

    def step(value: Expr) -> Expr:
        if id(value) not in done:
            found = rule(value)
            done[id(value)] = value, simple(_remade(value, step)) if found is None else found
        return done[id(value)][1]

    return step


def simple(value: Expr) -> Expr:
    """`value` without a choice or a test that its own form decides. Its operands are simple already."""
    match value:
        case Unary(op=Op.NOT, operand=Const() | Unary(op=Op.NOT) as operand):
            return negated(operand)
        case Binary(op=Op.LAND | Op.LOR as op, lhs=lhs, rhs=rhs):
            for known, other in ((lhs, rhs), (rhs, lhs)):
                if isinstance(known, Const):
                    return known if bool(known.value) is (op is Op.LOR) else other
        case Binary(lhs=Const(), rhs=Const()):
            return fold(value)
        case Select(cond=Const(value=held), then=then, orelse=orelse):
            return then if held else orelse
        case Select(cond=Unary(op=Op.NOT, operand=cond), then=then, orelse=orelse):
            return simple(replace(value, cond=cond, then=orelse, orelse=then))
        case Select(cond=cond):
            then, orelse = _known(value.then, cond, held=True), _known(value.orelse, cond, held=False)
            if then == orelse:
                return then
            if isinstance(then, Const) and isinstance(orelse, Const) and then.type == U1:
                return cond if then.value else negated(cond)
            return replace(value, then=then, orelse=orelse)
    return value


def swaps(taken: Mapping[Expr, Expr]) -> Callable[[Expr], Expr]:
    """A step that puts what `taken` gives for a local, an element or a row in its place."""
    return rewrite(lambda each: taken.get(each) if isinstance(each, Var | Load | TileLoad) else None)


def reads(*values: Expr) -> set[Place]:
    """The locals and the elements that `values` read."""
    return {each for each in nodes(*values) if isinstance(each, Var | Load)}


def _known(value: Expr, cond: Expr, *, held: bool) -> Expr:
    """`value` where `cond` is known to be `held`."""
    match value:
        case Select(cond=test, then=then, orelse=orelse) if test == cond:
            return then if held else orelse
    return Const(U1, held, span=cond.span) if value == cond else value


def _remade(value: Expr, step: Callable[[Expr], Expr]) -> Expr:
    """`value` with `step` taken on its operands, itself where they all stay."""
    made = mapped(value, step)
    return value if all(map(is_, children(value), children(made), strict=True)) else made
