"""What one pass of a loop does, as one expression for each thing it changes.

Capture has resolved the names, checked the types and written the conversions, so here the spellings of a computation
meet: a branch is a choice between two values, and a name for a term is the term."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from ..._internals.dataclass import value
from ..dtypes import U1
from ..ir import (
    Arange,
    Assign,
    Binary,
    Const,
    Dim,
    Expr,
    Fill,
    For,
    If,
    Load,
    Op,
    Param,
    Raise,
    Reduce,
    Select,
    SliceExpr,
    Stmt,
    Store,
    TileAssign,
    TileLoad,
    Unary,
    Var,
    While,
    is_elementwise,
    mapped,
)
from .constants import ADDS
from .exceptions import Kept
from .terms import Facts, Place, element, negated, rewrite, simple

READS = (Arange, Const, Dim, Fill, Param, Reduce, SliceExpr, TileLoad)


@dataclass
class Pass:
    """What the statements of one pass leave behind, written in what holds as the pass starts.

    held: what each local that the pass assigns and each element that it stores then holds.
    checks: the generated checks, each with the condition under which it raises.
    guarded: the locals and the elements that only some passes set."""

    held: dict[Place, Expr]
    checks: list[If] = field(default_factory=list)
    guarded: set[Place] = field(default_factory=set)

    def _branch(self, cond: Expr, then: tuple[Stmt, ...], orelse: tuple[Stmt, ...]) -> None:
        """Take both arms of a branch, and choose between what they leave."""
        if isinstance(cond, Const):
            self.run(then if cond.value else orelse)
            return
        one, other = (Pass({**self.held}).run(arm) for arm in (then, orelse))
        if one.checks or other.checks:
            raise Kept
        self.guarded |= one.guarded | other.guarded | (one.held.keys() ^ other.held.keys())
        for place in one.held | other.held:
            left, right = one.held.get(place, place), other.held.get(place, place)
            if left.type != right.type:
                raise Kept
            self.held[place] = simple(Select(left.type, cond, left, right, span=cond.span))

    def _element(self, access: Load | Store) -> Load:
        """The element of `access`, where the pass stores no other one of its tensor."""
        place = element(access)
        if any(isinstance(each, Load) and each.tensor == place.tensor and each != place for each in self.held):
            raise Kept
        return place

    def _read(self, value: Expr) -> Expr | None:
        """What stands for the node `value` at this point, None where only its operands may change."""
        if isinstance(value, Var):
            return self.held.get(value, value)
        if isinstance(value, Load):
            place = self._element(mapped(value, self.read))
            if (found := self.held.get(place, place)).type != value.type:
                raise Kept
            return found
        if not (isinstance(value, READS) or is_elementwise(value)):
            raise Kept
        return None

    def read(self, value: Expr) -> Expr:
        """`value` as this point of the pass finds it."""
        return rewrite(self._read)(value)

    def run(self, body: Iterable[Stmt]) -> Pass:
        """Take the statements of `body` one after another."""
        for statement in body:
            match statement:
                case Assign(var=var, value=value) | TileAssign(var=var, value=value):
                    self.held[var] = self.read(value)
                case Store():
                    store = mapped(statement, self.read)
                    self.held[self._element(store)] = store.value
                case If(then=(Raise(generated=True),), orelse=()):
                    self.checks.append(mapped(statement, self.read))
                    if isinstance(self.checks[-1].cond, Const):
                        raise Kept
                case If(cond=cond, then=then, orelse=orelse):
                    self._branch(self.read(cond), then, orelse)
                case _:
                    raise Kept
        return self


@value
class Counted:
    """A loop that counts up by one.

    after: what a pass leaves.
    index: the count, which starts at `first` and ends before `stop`.
    leaves: whether a pass is the last one, None for a loop that runs to its end."""

    after: Pass
    first: Expr
    index: Var
    leaves: Expr | None
    stop: Expr

    @classmethod
    def of(cls, loop: For | While, held: Mapping[Expr, Expr]) -> Counted:
        """Read `loop`. A `while` starts at what `held` has for its count, and may end at a flag it sets.

        A pass of too many steps after one another stays as it is, since the compiler walks a value by recursion."""
        flag, test = None, loop.cond if isinstance(loop, While) else None
        match test:
            case Binary(op=Op.LAND, lhs=Unary(op=Op.NOT, operand=Var() as flag), rhs=test):
                pass
        match loop, test:
            case For(var=index, lo=first, hi=stop, step=1, pipelined=False), None:
                pass
            case While(items=None), Binary(op=Op.LT, lhs=Var() as index, rhs=stop) if index in held:
                first = held[index]
            case _:
                raise Kept
        after = Pass({} if flag is None else {flag: Const(U1, value=False, span=loop.span)}).run(loop.body)
        if Facts().is_deep(*after.held.values()):
            raise Kept
        leaves = None if flag is None else after.held.pop(flag)
        if isinstance(loop, While) and not _is_by_one(after.held.pop(index, None), index, leaves):
            raise Kept
        if flag is not None and leaves is not None:
            after.held[flag] = Select(U1, leaves, Const(U1, value=True, span=loop.span), flag, span=loop.span)
        return cls(after=after, first=first, index=index, leaves=leaves, stop=stop)


def _is_by_one(step: Expr | None, index: Var, leaves: Expr | None) -> bool:
    """Whether a pass that ends with `step` as its count adds one to it, unless it is the last one."""
    match step:
        case Binary(op=op, lhs=lhs, rhs=Const(value=1)):
            return op in ADDS and lhs == index
        case Select(cond=cond, then=then, orelse=orelse) if leaves in (cond, negated(cond)):
            stayed, went = (then, orelse) if cond == leaves else (orelse, then)
            return stayed == index and _is_by_one(went, index, None)
    return False
