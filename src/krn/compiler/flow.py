"""What the statements of a kernel read, assign and reach."""

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace

from .._internals.dataclass import value
from .ir import (
    Assign,
    Atomic,
    Expr,
    For,
    If,
    Load,
    Stmt,
    Store,
    TileAssign,
    TileLoad,
    TileStore,
    Var,
    While,
    evaluated,
    expressions,
)
from .space import nested
from .validity import bodies, walk

READ, STORE = "read", "store"

type Access = Atomic | Load | Store | TileLoad | TileStore


@value
class ItemLoop:
    """A loop over `items` as the threads share it out.

    counts: how many passes it has along each axis.
    indexes: what counts its passes, one name an axis.
    shares: what decides which thread runs a pass. Loops that agree on it give a pass of one number to one thread."""

    counts: tuple[Expr, ...]
    indexes: tuple[Var, ...]
    shares: tuple[Expr | int | bool, ...]


@value
class Flow:
    """What one block of a kernel, in a loop or under a test, hands on, found once for all the trials of the kernel.

    carried: the names that it assigns and that its next pass may read before.
    lasting: those too, and the ones that it assigns for what follows it.
    placing: the names that decide what it reaches (`placing`).
    written: the tensors that it changes."""

    carried: frozenset[str] = frozenset()
    lasting: frozenset[str] = frozenset()
    placing: frozenset[str] = frozenset()
    written: frozenset[tuple[str, ...]] = frozenset()


def accessed(body: Sequence[Stmt]) -> Iterator[Access]:
    """Every access of a tensor in `body`."""
    yield from (each for each in walk(tuple(body)) if isinstance(each, Store | TileStore))
    yield from (each for each in expressions(body) if isinstance(each, Atomic | Load | TileLoad))


def assigned(body: tuple[Stmt, ...], *, tiles: bool = False) -> set[str]:
    """The names of the numbers that `body` assigns, and with `tiles` those of its tiles too."""
    kinds = (Assign, For, TileAssign) if tiles else (Assign, For)
    return {each.var.name for each in walk(body) if isinstance(each, kinds)}


def assignments(body: tuple[Stmt, ...]) -> Mapping[str, Sequence[Assign]]:
    """Where `body` assigns each of its numbers."""
    found: defaultdict[str, list[Assign]] = defaultdict(list)
    for each in walk(body):
        if isinstance(each, Assign):
            found[each.var.name].append(each)
    return found


def exposed(body: Sequence[Stmt], settled: set[str]) -> set[str]:
    """The names that `body` may read before it assigns them; `settled` gains those it surely assigns."""
    found: set[str] = set()
    for each in body:
        found |= {*_uses(each)} - settled
        after = settled | ({each.var.name} if isinstance(each, Assign | TileAssign | For) else set())
        arms = [(inner, {*after}) for inner in bodies(each)]
        found |= {name for inner, before in arms for name in exposed(inner, before)}
        if isinstance(each, If):
            settled.update(arms[0][1] & arms[1][1])
        elif not isinstance(each, For):
            settled.update(after)
    return found


def has_loops(statement: Stmt, loops: Collection[Expr]) -> bool:
    """Whether a statement is or holds one of these loops over items."""
    return any(isinstance(each, While) and each.items in loops for each in walk((statement,)))


def flows(body: tuple[Stmt, ...]) -> Mapping[int, Flow]:
    """What each block inside `body` hands on, by the id of the block."""
    reads, found = dict[int, Counter[str]](), {id(()): Flow()}

    def counted(block: tuple[Stmt, ...]) -> Counter[str]:
        reads[id(block)] = total = Counter(name for each in block for name in _uses(each))
        for inner in (inner for each in block for inner in bodies(each)):
            total.update(counted(inner))
        return total

    uses = counted(body)
    for holder, block in ((each, inner) for each in walk(body) for inner in bodies(each) if inner):
        inside, made = reads[id(block)], assigned(block, tiles=True)
        carried, ends = made & exposed(block, set()), {name for name in made if uses[name] > inside[name]}
        found[id(block)] = Flow(carried=frozenset(carried), lasting=frozenset(carried | ends))
        if isinstance(holder, While) and holder.items is not None:
            found[id(block)] = replace(found[id(block)], placing=placing(block), written=written(block))
    return found


def named(body: Iterable[Stmt]) -> set[str]:
    """The names that `body` reads."""
    return {each.name for each in expressions(body) if isinstance(each, Var)}


def placing(body: tuple[Stmt, ...]) -> frozenset[str]:
    """The names that decide which elements `body` reaches or what it runs, and what those come from."""
    names, made = set[str](), assignments(body)
    roots = [at for each in accessed(body) if not isinstance(each, TileLoad | TileStore) for at in each.index]
    roots += [each.cond for each in walk(body) if isinstance(each, If | While)]
    roots += [end for each in walk(body) if isinstance(each, For) for end in (each.lo, each.hi)]
    while roots:
        fresh = {each.name for each in nested(roots.pop()) if isinstance(each, Var)} - names
        names |= fresh
        roots += [each.value for name in fresh for each in made.get(name, ())]
    return frozenset(names)


def rewritten(body: Sequence[Stmt], change: Callable[[Stmt], Sequence[Stmt] | None]) -> tuple[Stmt, ...]:
    """`body` with what `change` gives in place of a statement, tried inside it where that is None."""
    found: list[Stmt] = []
    for each in body:
        if (given := change(each)) is not None:
            found += given
        elif isinstance(each, If):
            found.append(replace(each, then=rewritten(each.then, change), orelse=rewritten(each.orelse, change)))
        else:
            found.append(replace(each, body=rewritten(each.body, change)) if isinstance(each, For | While) else each)
    return tuple(found)


def written(body: tuple[Stmt, ...]) -> frozenset[tuple[str, ...]]:
    """The tensors that `body` changes."""
    return frozenset(each.tensor.path for each in accessed(body) if not isinstance(each, Load | TileLoad))


def _uses(statement: Stmt) -> Iterator[str]:
    """The names that a statement reads itself, one for each time, and not what it assigns or the ones inside it."""
    return (each.name for at in evaluated(statement) for each in nested(at) if isinstance(each, Var))
