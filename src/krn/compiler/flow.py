"""What the statements of a kernel read, assign and reach."""

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace

from .._internals.dataclass import value
from .ir import Assign, Atomic, Expr, For, If, Load, Stmt, Store, TileAssign, TileLoad, TileStore, Var, While
from .space import nested
from .validity import bodies, children, walk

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
        own = each.var if isinstance(each, Assign | TileAssign | For) else None
        given = [each.value] if isinstance(each, Assign | TileAssign) else [at for at in children(each) if at != own]
        found |= {name.name for at in given for name in nested(at) if isinstance(name, Var)} - settled
        after = settled | ({own.name} if own else set())
        arms = [(inner, {*after}) for inner in bodies(each)]
        found |= {name for inner, before in arms for name in exposed(inner, before)}
        if isinstance(each, If):
            settled.update(arms[0][1] & arms[1][1])
        elif not isinstance(each, For):
            settled.update(after)
    return found


def expressions(body: Iterable[Stmt]) -> Iterator[Expr]:
    """Every expression in the statements of `body` and in those inside them."""
    for statement in walk(tuple(body)):
        for child in children(statement):
            yield from nested(child)


def has_loops(statement: Stmt, loops: Collection[Expr]) -> bool:
    """Whether a statement is or holds one of these loops over items."""
    return any(isinstance(each, While) and each.items in loops for each in walk((statement,)))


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
