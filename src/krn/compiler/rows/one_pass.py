"""What one pass of a loop does, as one expression for each thing it changes.

Capture has resolved the names, checked the types and written the conversions, so here the spellings of a computation
meet: a branch is a choice between two values, and a name for a term is the term."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import reduce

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
from .terms import Facts, Place, as_type, conjuncts, element, negated, reads, rewrite, simple, swaps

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
        """Read `loop`. A `while` starts at what `held` has for its count.

        It may end at a flag that a pass sets, or at the first pass whose own test fails, which does nothing else. A
        pass of too many steps after one another stays as it is, since the compiler walks a value by recursion."""
        body, span, tests = loop.body, loop.span, conjuncts(loop.cond) if isinstance(loop, While) else []
        flag, no, yes = None, *(Const(U1, value=each, span=span) for each in (False, True))
        bounds = [each for each in tests if isinstance(each, Binary) and each.op is Op.LT and each.lhs in held]
        match loop, bounds:
            case For(var=index, lo=first, hi=stop, step=1, pipelined=False), _:
                pass
            case While(items=None), [Binary(lhs=Var() as index, rhs=stop) as bound, *_]:
                first = held[index]
                tests.remove(bound)
            case _:
                raise Kept
        match tests:
            case [Unary(op=Op.NOT, operand=Var() as flag)] if held.get(flag) == no:
                pass
            case [_, *_]:
                flag = Var(U1, f"{index.name}.last", span=span)
                goes_on = reduce(lambda one, other: Binary(U1, Op.LAND, one, other, span=span), tests)
                body = (If(goes_on, body, (Assign(flag, yes, span=span),), span=span),)
        after = Pass({} if flag is None else {flag: no}).run(body)
        if Facts().is_deep(*after.held.values()):
            raise Kept
        leaves = None if flag is None else after.held.pop(flag)
        if isinstance(loop, While) and not _is_by_one(after.held.pop(index, None), index, leaves):
            raise Kept
        if flag is not None and leaves is not None:
            after.held[flag] = Select(U1, leaves, yes, flag, span=span)
        return cls(after=after, first=first, index=index, leaves=leaves, stop=stop)

    def turned(self) -> Counted:
        """The same passes counted from the last one to the first, between bounds that no pass changes."""
        if not reads(self.first, self.stop).isdisjoint(self.after.held):
            raise Kept
        index, kind, span = self.index, self.index.type, self.index.span
        ends = Binary(kind, Op.ADD, as_type(index.dtype, self.first), as_type(index.dtype, self.stop), span=span)
        last = Binary(kind, Op.SUB, ends, Const(kind, 1, span=span), span=span)
        turn = swaps({index: Binary(kind, Op.SUB, last, index, span=span)})

        def place(at: Place) -> Place:
            return mapped(at, turn) if isinstance(at, Load) else at

        held = {place(at): turn(value) for at, value in self.after.held.items()}
        checks = [mapped(each, turn) for each in self.after.checks]
        after = Pass(held, checks, {*map(place, self.after.guarded)})
        return replace(self, after=after, leaves=None if self.leaves is None else turn(self.leaves))


def _is_by_one(step: Expr | None, index: Var, leaves: Expr | None) -> bool:
    """Whether a pass that ends with `step` as its count adds one to it, unless it is the last one."""
    match step:
        case Binary(op=op, lhs=lhs, rhs=Const(value=1)):
            return op in ADDS and lhs == index
        case Select(cond=cond, then=then, orelse=orelse) if leaves in (cond, negated(cond)):
            stayed, went = (then, orelse) if cond == leaves else (orelse, then)
            return stayed == index and _is_by_one(went, index, None)
    return False
