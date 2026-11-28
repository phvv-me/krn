"""Folds the named tile bindings of a kernel into the statement that reads them, so an elementwise chain is one
expression.

A named binding is a region of its own: the printer keeps each of its elements in a local array and fills the array in
a loop of its own, and a store that reads it cannot take the wide path. A binding whose value reads its operands
elementwise, with no collective, becomes a `Local` of the statement that reads it, which evaluates the value once per
element where that statement reads it. A binding that a statement reads other than in place, or that more than one
statement reads, stays a binding. The masked raises that guard a statement read with it: they take the same `Local`
beside it, so a checked chain folds too.

A binding folds only when all of these hold: its name is bound once in the whole kernel; every statement that reads
the name stands later in the block of the binding itself, none in a nested block, and all of them end in one sink; each
read is in place; the names its value reads are not bound again before the sink; and a value that loads from memory
crosses no write, so only bindings and masked raises stand between it and its sink, and the sink does not store to a
tensor it loads. A block is folded in a loop, a branch or the kernel body; the body of a `try` is not folded.
"""

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace

from .._internals.dataclass import value
from ..frontend.memory import Space
from .ir import (
    TABLE_PREFIX,
    Assign,
    Const,
    Dim,
    Expr,
    Fill,
    For,
    If,
    Intrinsic,
    Kernel,
    Local,
    Param,
    Raise,
    RingRead,
    Stmt,
    TileAssign,
    TileLoad,
    TileStore,
    TileType,
    Var,
    While,
    is_elementwise,
    mentions,
)
from .space import nested
from .validity import children, walk


@value
class Names:
    """How many statements bind each tile name of a kernel, and how many read it."""

    bound: Counter[str]
    reads: Counter[str]


def fold_locals(kernel: Kernel) -> Kernel:
    """Return `kernel` with each elementwise binding folded into the one statement that reads it."""
    statements = tuple(walk(kernel.body))
    names = Names(
        bound=Counter(name for stmt in statements for name in _bound_names(stmt)),
        reads=Counter(name for stmt in statements for name in _read_names(stmt)),
    )
    return replace(kernel, body=_fold_block(kernel.body, names))


def _fold_block(body: Sequence[Stmt], names: Names) -> tuple[Stmt, ...]:
    """Return a block with each folded binding removed and its readers given the binding's value as locals."""
    folds = _folds(body, names)
    out: list[Stmt] = []
    for index, stmt in enumerate(body):
        if index in folds:
            continue
        sink = _sink(body, folds, index)
        bindings = [binding for earlier, (binding, end) in sorted(folds.items()) if end == sink and earlier < index]
        out.append(_nested(_reading(stmt, bindings), names))
    return tuple(out)


def _folds(body: Sequence[Stmt], names: Names) -> dict[int, tuple[TileAssign, int]]:
    """Return each binding of a block that folds, with the statement it folds into, keyed by its index."""
    folds: dict[int, tuple[TileAssign, int]] = {}
    for index in reversed(range(len(body))):
        binding = body[index]
        if not isinstance(binding, TileAssign):
            continue
        sink = _fold_end(body, index, binding, folds, names)
        if sink is not None:
            folds[index] = (binding, sink)
    return folds


def _sink(body: Sequence[Stmt], folds: dict[int, tuple[TileAssign, int]], index: int) -> int:
    """Return the statement whose step reads what the statement at `index` reads: the one a folded binding folds into,
    the one after a masked raise, which that statement's check guards, and any other statement itself."""
    if index in folds:
        return folds[index][1]
    stmt = body[index]
    if isinstance(stmt, Raise) and stmt.cond is not None and index + 1 < len(body):
        return _sink(body, folds, index + 1)
    return index


def _fold_end(
    body: Sequence[Stmt], index: int, binding: TileAssign, folds: dict[int, tuple[TileAssign, int]], names: Names
) -> int | None:
    """Return the statement the binding at `index` folds into, or None when it stays a binding."""
    name = binding.var.name
    if names.bound[name] != 1:
        return None
    readers = [later for later in range(index + 1, len(body)) if name in _read_names(body[later])]
    ends = {_sink(body, folds, later) for later in readers}
    if len(ends) != 1 or len(readers) != names.reads[name]:
        return None
    sink = ends.pop()
    foldable = _foldable(binding, [body[later] for later in readers], body[sink], body[index + 1 : sink])
    return sink if foldable else None


def _foldable(binding: TileAssign, readers: Sequence[Stmt], sink: Stmt, between: Sequence[Stmt]) -> bool:
    """Return whether `binding` can move into its readers.

    Its value must be elementwise and each reader must read it in place. The names its value reads must keep their
    values until the sink, so none may be bound in between. A value that reads memory must not cross a write, nor may
    its sink store to what it reads."""
    tile = binding.var.type
    if not isinstance(tile, TileType) or 0 in tile.shape or not _lanewise_tree(binding.value, tile.shape):
        return False
    if not all(_in_place_statement(stmt, binding.var.name, tile.shape) for stmt in readers):
        return False
    rebound = {name for stmt in walk(tuple(between)) for name in _bound_names(stmt)}
    if _read_names(binding) & rebound:
        return False
    loads = [node for node in nested(binding.value) if isinstance(node, TileLoad)]
    if not loads:
        return True
    loaded = {load.tensor.path for load in loads}
    stores_loaded = isinstance(sink, TileStore) and sink.tensor.path in loaded
    return not stores_loaded and all(isinstance(stmt, TileAssign | Raise) for stmt in between)


def _reading(stmt: Stmt, bindings: Sequence[TileAssign]) -> Stmt:
    """Return `stmt` with the value it stores or binds, or the check and values it raises, inside the locals of the
    `bindings` it reads."""
    match stmt:
        case TileStore(value=expr) | TileAssign(value=expr):
            return replace(stmt, value=_local(expr, bindings))
        case Raise(cond=Expr() as cond, values=values):
            return replace(stmt, cond=_local(cond, bindings), values=tuple(_local(expr, bindings) for expr in values))
    return stmt


def _local(expr: Expr, bindings: Sequence[TileAssign]) -> Expr:
    """Return `expr` inside the locals of the `bindings` it reads, directly or through another, earliest outermost, as a
    later value may read an earlier one."""
    wanted = _expression_names(expr)
    kept: list[TileAssign] = []
    for binding in reversed(bindings):
        if binding.var.name in wanted:
            kept.append(binding)
            wanted |= _expression_names(binding.value)
    for binding in kept:
        expr = Local(expr.type, binding.var.name, binding.value, expr, span=expr.span)
    return expr


def _nested(stmt: Stmt, names: Names) -> Stmt:
    """Return `stmt` with the blocks it holds folded the same way."""
    match stmt:
        case For(body=inner) | While(body=inner):
            return replace(stmt, body=_fold_block(inner, names))
        case If(then=then, orelse=orelse):
            return replace(stmt, then=_fold_block(then, names), orelse=_fold_block(orelse, names))
    return stmt


def _expressions(stmt: Stmt) -> Iterator[Expr]:
    """Yield the expressions a statement holds, except the variable it binds."""
    binder = stmt.var if isinstance(stmt, TileAssign | Assign | For) else None
    return (expr for expr in children(stmt) if expr is not binder)


def _bound_names(stmt: Stmt) -> Iterator[str]:
    """Yield the names a statement binds: its own variable, and each local its expressions hold."""
    match stmt:
        case TileAssign(var=var) | Assign(var=var) | For(var=var):
            yield var.name
    for root in _expressions(stmt):
        for node in nested(root):
            if isinstance(node, Local):
                yield node.name


def _read_names(stmt: Stmt) -> set[str]:
    """Return the tile names a statement reads in its expressions."""
    return {name for root in _expressions(stmt) for name in _expression_names(root)}


def _expression_names(expr: Expr) -> set[str]:
    """Return the variable names an expression reads."""
    return {node.name for node in nested(expr) if isinstance(node, Var)}


def _lanewise_tree(expr: Expr, shape: tuple[int, ...]) -> bool:
    """Return whether `expr` computes each element of `shape` from its own lane, with no collective in it.

    Every tile node must be a leaf or an elementwise step of `shape`, and every scalar node must be a leaf or an
    elementwise step too, so no collective hides in a scalar."""
    if isinstance(expr.type, TileType) and expr.shape != shape:
        return False
    if _is_leaf(expr):
        return True
    return _is_lanewise(expr) and all(_lanewise_tree(child, shape) for child in children(expr))


def _in_place_statement(stmt: Stmt, name: str, shape: tuple[int, ...]) -> bool:
    """Return whether a store, a binding or a masked raise reads `name` only at the elements it is computed at.

    The slices of a store are not part of its value, so a read there never counts as in place."""
    match stmt:
        case TileStore(slices=slices, value=expr):
            return not any(mentions(part, name) for part in slices) and _reads_in_place(expr, name, shape)
        case TileAssign(value=expr):
            return _reads_in_place(expr, name, shape)
        case Raise(cond=Expr() as cond, values=values):
            return all(_reads_in_place(expr, name, shape) for expr in (cond, *values))
    return False


def _reads_in_place(expr: Expr, name: str, shape: tuple[int, ...]) -> bool:
    """Return whether every read of `name` in `expr` happens at the element `expr` is evaluated at.

    Each node that reads it must be the variable itself or an elementwise step of `shape`."""
    if not mentions(expr, name) or isinstance(expr, Var):
        return True
    return (
        _is_lanewise(expr)
        and expr.shape == shape
        and all(_reads_in_place(child, name, shape) for child in children(expr))
    )


def _is_lanewise(expr: Expr) -> bool:
    """Return whether `expr` is one elementwise step on its own lane."""
    return is_elementwise(expr) or (isinstance(expr, Intrinsic) and expr.name.startswith(TABLE_PREFIX))


def _is_leaf(expr: Expr) -> bool:
    """Return whether `expr` reads its value without a step.

    A leaf is a variable, a constant or a parameter, a fill outside shared memory, or a load of a launch tensor."""
    match expr:
        case Var() | Const() | Param() | Dim():
            return True
        case Fill(space=space):
            return space is not Space.SHARED
        case TileLoad():
            return not isinstance(expr, RingRead) and expr.tensor.space is Space.GLOBAL
    return False
