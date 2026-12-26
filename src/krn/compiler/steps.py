from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, MutableMapping, Sequence
from itertools import chain, product

from .._internals.dataclass import value
from ..errors import CaptureError, Span
from .dtypes import U32, Dtype
from .flow import READ, STORE, ItemLoop, accessed, assigned, exposed, has_loops, written
from .ir import (
    Assign,
    Atomic,
    Const,
    Effect,
    Expr,
    Intrinsic,
    Space,
    Stmt,
    Store,
    TileAssign,
    TileLoad,
    TileStore,
    Var,
    While,
)
from .outside import Outside, is_by_one
from .races import settled
from .totals import totalled
from .updates import bare
from .validity import bodies, walk

STEP = "grid.step"

type Place = tuple[Expr | int, ...]


@value
class _Step:
    """What a statement does to the tensors of the launch.

    accesses: how each tensor is accessed and where, by its path: a number stands for that index of the loop, and a tile
    has no place.
    alone: whether the first thread alone runs it.
    loop: the loop over items that the statement is, None for one that no loop shares out."""

    accesses: Mapping[tuple[str, ...], Collection[tuple[str, Place]]]
    alone: bool
    loop: ItemLoop | None

    def _is_shared(self, path: tuple[str, ...], later: _Step) -> bool:
        """Whether threads of the two steps may take the same element of a tensor that one of them changes."""
        ways, places = map(set, zip(*self.accesses[path], *later.accesses[path], strict=True))
        if len(ways) == 1 and ways != {STORE}:
            return False
        if self.loop is None or later.loop is None or self.loop.shares != later.loop.shares or len(places) > 1:
            return True
        return not {*range(len(self.loop.indexes))} <= {*places.pop()}

    def clashes(self, later: _Step) -> bool:
        """Whether `later` may miss what this step did to a tensor, or undo what it reads, without a wait."""
        if self.alone and later.alone:
            return False
        return any(self._is_shared(path, later) for path in self.accesses.keys() & later.accesses.keys())


def _accesses(statement: Stmt, indexes: Sequence[Expr]) -> Mapping[tuple[str, ...], Collection[tuple[str, Place]]]:
    """How a statement and those inside it access each launch tensor, and where."""
    found: defaultdict[tuple[str, ...], set[tuple[str, Place]]] = defaultdict(set)
    for each in accessed((statement,)):
        if each.tensor.space is Space.GLOBAL:
            index = () if isinstance(each, TileLoad | TileStore) else map(bare, each.index)
            how = str(each.op) if isinstance(each, Atomic) else STORE if isinstance(each, Store | TileStore) else READ
            found[each.tensor.path].add((how, tuple(indexes.index(at) if at in indexes else at for at in index)))
    return found


def _steps(statement: Stmt, loops: Mapping[Expr, ItemLoop]) -> list[_Step]:
    """The loops over items in a statement and what stands around them, itself where it holds none."""
    loop = loops.get(statement.items) if isinstance(statement, While) and statement.items is not None else None
    if loop is None and has_loops(statement, loops):
        return [step for each in chain.from_iterable(bodies(statement)) for step in _steps(each, loops)]
    accesses = _accesses(statement, () if loop is None else loop.indexes)
    return [_Step(accesses=accesses, alone=is_by_one(statement), loop=loop)]


def _refuse_kept(before: tuple[Stmt, ...], rest: tuple[Stmt, ...]) -> None:
    """Refuse a tile that `rest` needs from `before`, of a tensor that the kernel changes.

    What follows a wait loads its tiles again, and would find what was stored since."""
    tiles = [each for each in walk(before) if isinstance(each, TileAssign)]
    changed = written((*before, *rest)) & {each.tensor.path for each in accessed(tiles)}
    if changed and (needed := {each.var.name for each in tiles} & exposed(rest, set())):
        raise CaptureError(
            rest[0].span,
            f"`{min(needed)}` holds elements that a loop over `items` changes before the last use of them, and no "
            "thread keeps them till then. Instead: store them in an array of their own before the loop",
        )


def _started_again(before: tuple[Stmt, ...], rest: tuple[Stmt, ...], names: Mapping[str, Var]) -> tuple[Stmt, ...]:
    """The names that both assign, set to 0 where `rest` needs nothing that `before` left there.

    A value does not outlive the launch that a wait ends, and a loop takes the names that it assigns from before it."""
    again = assigned(before) & assigned(rest) - exposed(rest, set())
    span, kinds = rest[0].span, [(names[name], names[name].type) for name in sorted(again)]
    return tuple(
        Assign(var, Const(kind, 0, span=span), span=span)
        for var, kind in kinds
        if isinstance(kind, Dtype) and (kind.is_int or kind.is_float)
    )


def waits(
    body: Sequence[Stmt],
    loops: Mapping[Expr, ItemLoop],
    repeated: Callable[[Stmt], bool],
    names: MutableMapping[str, Var],
    updates: Collection[Span],
) -> tuple[Stmt, ...]:
    """`body` with a wait for every thread before each statement that needs what a loop before it did.

    The threads of a launch do not wait for each other between two loops, so a second loop that reads other elements
    than its own thread wrote in the first would find some of them unwritten. The wait ends the launch: what follows
    runs in the next one. Inside a loop there is no such wait, and what would need one is refused.

    loops: each loop over items by the index of its passes.
    repeated: whether a statement runs loops over items again and again.
    names: the locals of the kernel, which gain the totals that the threads keep.
    updates: where the kernel updates an element with an operator."""
    if not loops:
        return tuple(body)
    found: list[Stmt] = []
    before: list[_Step] = []
    settling = Outside(loops).settled(settled(tuple(body), loops, updates))
    for number, statement in enumerate(settling):
        steps = _steps(statement, loops)
        if repeated(statement) and any(each.clashes(later) for each, later in product(steps, steps)):
            raise CaptureError(
                statement.span,
                "a pass of this loop needs what the pass before it did in a loop over `items`, and the threads of a "
                "launch do not wait for each other inside a loop. Instead: call the kernel once a pass",
            )
        if any(each.clashes(later) for each, later in product(before, steps)):
            _refuse_kept(settling[:number], settling[number:])
            again = _started_again(settling[:number], settling[number:], names)
            found += [Effect(Intrinsic(U32, STEP, span=statement.span), span=statement.span), *again]
            before = []
        before += steps
        found.append(statement)
    return totalled(found, loops, names)
