from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace

from ..errors import CaptureError
from ..frontend.atomic import AtomicOp
from .constants import PHYSICAL
from .dtypes import U1, U64
from .flow import ItemLoop, accessed, assigned, assignments, expressions, has_loops, named, rewritten
from .ir import (
    Assign,
    Binary,
    Const,
    Expr,
    For,
    If,
    Intrinsic,
    Load,
    Op,
    Reduce,
    Scan,
    Space,
    Stmt,
    Store,
    TileAssign,
    TileLoad,
    TileStore,
    Var,
    While,
)
from .space import nested
from .updates import alike, bare, changed, combined, joined
from .validity import walk

IDEMPOTENT = frozenset({AtomicOp.AND, AtomicOp.MAX, AtomicOp.MIN, AtomicOp.OR})


def _by_one(statements: Sequence[Stmt]) -> If:
    """`statements` run by the first thread of the launch alone."""
    span = statements[0].span
    rank = Intrinsic(U64, "grid.thread_rank", span=span)
    return If(Binary(U1, Op.EQ, rank, Const(U64, 0, span=span), span=span), tuple(statements), (), span=span)


def is_by_one(statement: Stmt) -> bool:
    """Whether `_by_one` made `statement`."""
    return isinstance(statement, If) and bool(statement.then) and statement.cond == _by_one(statement.then).cond


def is_repeatable(body: Sequence[Stmt]) -> bool:
    """Whether all threads of a block may run `body` from top to end and leave what one thread would.

    They store the same numbers, or a part of a row each, and wait for each other where they fold or scan a row. So no
    thread may store into a tensor that another still has to read, or read one that another may still be storing."""
    once, often, read = (set[tuple[str, ...]]() for _ in range(3))
    for statement in body:
        met = [each for each in accessed((statement,)) if each.tensor.space is Space.GLOBAL]
        stores = {each.tensor.path for each in met if isinstance(each, Store)}
        shared = {each.tensor.path for each in met if isinstance(each, TileStore)}
        loads = {each.tensor.path for each in met if isinstance(each, Load | TileLoad)}
        if loads & (often | stores | shared):
            return False
        is_plain = isinstance(statement, Assign | Store | TileAssign | TileStore)
        if is_plain and any(isinstance(each, Reduce | Scan) for each in expressions((statement,))):
            once, often, read = set(), set(), set()
        read |= loads
        if (stores | shared) & read:
            return False
        often |= shared | (stores & once if is_plain else stores)
        once |= stores
    return True


def _stores(statement: Stmt) -> list[Store]:
    """The stores of a statement into elements of the launch's tensors."""
    return [each for each in walk((statement,)) if isinstance(each, Store) and each.tensor.space is Space.GLOBAL]


class Outside:
    """What a kernel does around its loops over items, which every thread runs.

    A number that each thread computes for itself is no change. A store is one thread's, but for the update that joins
    the totals which the threads kept in a loop, `out[0] += total`: each of them adds its own.

    loops: the loops over items by the index of their passes.
    held: what a loop left in a name, by the operation of the total that it is, None for the value of some pass.
    placed: the names that say which thread runs, with which a kernel shares out its work itself.
    starts: what a name held before, without its conversions."""

    def __init__(self, loops: Mapping[Expr, ItemLoop]) -> None:
        self.loops = loops
        self.held: dict[str, AtomicOp | None] = {}
        self.placed: set[str] = set()
        self.starts: dict[str, Expr] = {}

    def _inside(self, statement: Stmt, after: Collection[str]) -> Stmt:
        """A statement that is or holds loops over items, with what stands around them inside it done once."""
        match statement:
            case While(items=Var() as index, body=body) if index in self.loops:
                made = assignments(body)
                self.held |= {name: self._total(name, made.get(name, ())) for name in assigned(body)}
            case For(body=body) | While(body=body):
                return replace(statement, body=self.settled(body, after))
            case If(then=then, orelse=orelse):
                return replace(statement, then=self.settled(then, after), orelse=self.settled(orelse, after))
        return statement

    def _joins(self, store: Store, used: Collection[str]) -> bool:
        """Whether a store adds a thread's own total to an element, as `out[0] += total` does."""
        if (found := changed(store)) is None:
            return False
        op, _, term = found
        name = bare(term, store.tensor.type.dtype)
        apart = {each.name for index in store.index for each in nested(index) if isinstance(each, Var)}
        return isinstance(name, Var) and self.held.get(name.name) == alike(op) and apart.isdisjoint(used)

    def _note(self, statement: Stmt, *, has_held: bool) -> None:
        """Keep what the names that a statement assigns hold after it.

        has_held: whether it reads what a loop left."""
        for each in walk((statement,)):
            if isinstance(each, Assign):
                name, value = each.var.name, bare(each.value, each.var.dtype)
                self.held.pop(name, None)
                self.starts[name] = value
                if has_held:
                    is_whole = isinstance(value, Var) and value.dtype.bits <= each.var.dtype.bits
                    self.held[name] = self.held.get(value.name) if is_whole else None

    def _once(self, run: Sequence[Stmt], after: Collection[str]) -> Sequence[Stmt]:
        """The statements of `run`, none of which holds a loop over items, with each store made once.

        after: the names that are read after them."""
        passed = [self._pass(statement) for statement in run]
        if not any(map(_stores, run)):
            return run
        needed = {*after}
        found: list[Stmt] = []
        alone: list[Stmt] = []
        for statement, shared in reversed([*zip(run, passed, strict=True)]):
            names, stores = assigned((statement,)), _stores(statement)
            if shared is None and (names or stores) and names.isdisjoint(needed):
                alone.insert(0, statement)
                continue
            if alone and any(isinstance(each, Load) for each in expressions((statement,))):
                found.insert(0, _by_one(alone))
                alone = []
            needed |= named((statement,))
            found.insert(0, shared or (self._shared_out(statement, stores) if stores else statement))
        return [*([_by_one(alone)] if any(map(_stores, alone)) else alone), *found]

    def _pass(self, statement: Stmt) -> Stmt | None:
        """What every thread does of a statement, None where one thread is to do it if it stores."""
        reads = named((statement,))
        used = reads & self.held.keys()
        physical = (each.name for each in expressions((statement,)) if isinstance(each, Intrinsic))
        if self.placed & reads or any(name.startswith(PHYSICAL) for name in physical):
            self.placed |= assigned((statement,))
            return statement
        if used and _stores(statement):
            if isinstance(statement, Store) and self._joins(statement, used):
                return joined(statement)
            name = min(used)
            raise CaptureError(
                statement.span,
                f"`{name}` holds here what one thread left in it in a loop over `items`, which many threads share. "
                f"Instead: start `{name}` at 0, add to it in the loop, and join the totals of the threads with "
                f"`out[0] += {name}`; or fold with `x.sum()`, `x.max()` or a generator",
            )
        self._note(statement, has_held=bool(used))
        return None

    def _shared_out(self, statement: Stmt, stores: Sequence[Store]) -> Stmt:
        """`statement`, whose names every thread needs, with its stores left to one thread."""
        changes = {each.tensor.path for each in stores}
        if any(isinstance(each, Load) and each.tensor.path in changes for each in expressions((statement,))):
            raise CaptureError(
                statement.span,
                "a loop over `items` needs a number that this statement computes from what it stores itself. "
                "Instead: compute the number in a statement before the one that stores",
            )
        return rewritten((statement,), lambda each: (_by_one((each,)),) if each in stores else None)[0]

    def _total(self, name: str, changes: Sequence[Assign]) -> AtomicOp | None:
        """The operation of the total that a loop keeps in `name`, None where threads cannot join it."""
        ops, start = {combined(each.value, each.var) for each in changes}, self.starts.get(name)
        joint = ops.pop() if len(ops) == 1 else None
        is_empty = isinstance(start, Const) and start.value == 0
        return joint if joint in IDEMPOTENT or (is_empty and joint in (AtomicOp.ADD, AtomicOp.XOR)) else None

    def settled(self, body: Sequence[Stmt], after: Collection[str] = ()) -> tuple[Stmt, ...]:
        """`body` with each store around its loops made once.

        after: the names that are read after `body`."""
        found: list[Stmt] = []
        start = 0
        for number in [number for number, statement in enumerate(body) if has_loops(statement, self.loops)]:
            later = named(body[number:]) | {*after}
            found += [*self._once(body[start:number], later), self._inside(body[number], later)]
            start = number + 1
        return (*found, *self._once(body[start:], after))
