"""The checked signature of a device function: the types its parameters and result are declared with, and its effects,
transitively through the device functions its body calls by name.

A `FunctionVal` is the one representation of a named `def`, a local `def` and a `lambda`, so a signature is computed
from the definition it holds and never kept apart from it. Capture checks a call against the declared types, and the
effects of a callee reach its caller, so a summary is what a callback has to satisfy.
"""

import ast
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from krn._internals import operation
from krn._internals.dataclass import value

from . import binding
from .blocks import DeclaredTile, tile_annotation
from .dtypes import Dtype
from .source import Resolved

if TYPE_CHECKING:
    from .capture import FunctionVal

# the composed collectives: capture inlines the `cg` kernels that spell them with shuffles, so no row prints them
COMPOSED = frozenset({"block.sum"})
GROUPS = ("", *operation.Group)  # the threads a collective needs, narrowest first; "" is none


def collective(name: str) -> bool:
    """Whether a call of `name` makes every thread of its group join: a collective operation, a name one prints, one the
    catalog holds, or a composed one."""
    return name in COMPOSED or operation.is_collective(name)


def group_of(target: str) -> str:
    """The threads that must all reach a collective: the group its operation declares, else its warp, its block, or the
    grid of a grid or cluster operation."""
    if (declared := operation.group_named(target)) is not None:
        return declared
    if target.startswith("warp."):
        return "warp"
    return "grid" if target.startswith(("grid.", "cluster.", "cg.")) else "block"


@value
class Unbound:
    """An annotation that names a type parameter of a generic function: each call binds it, so it is kept as written."""

    text: str


type Typed = Resolved | Unbound | DeclaredTile | None


@value
class Parameter:
    name: str
    type: Typed  # None when the parameter is not annotated
    default: bool  # a call may leave it out


@value
class Effects:
    """What a call does besides computing its result. `reads` and `writes` name the parameters it loads from and stores
    into, directly or through a callee; `synchronizes` marks a barrier or a collective every thread of a group must
    join, and `group` names the widest such group (`GROUPS`), which is what a condition around the call must agree on;
    `allocates` marks shared memory; `opaque` marks a call through a parameter, whose device function only the call site
    knows."""

    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    synchronizes: bool = False
    group: str = ""
    raises: bool = False
    allocates: bool = False
    opaque: bool = False


@value
class Signature:
    parameters: tuple[Parameter, ...]
    result: Typed
    effects: Effects


def signature_of(fn: FunctionVal, types: Mapping[str, Dtype]) -> Signature:
    """The declared types of `fn` and its effects. `types` binds the type parameters of the scope `fn` is called from,
    and a type parameter of `fn` itself is `Unbound`, since each call binds it."""
    definition = fn.definition
    generic = {p.name for p in definition.type_params if isinstance(p, ast.TypeVar)}
    parameters = tuple(
        Parameter(name=arg.arg, type=_declared(fn, arg.annotation, generic, types), default=default is not None)
        for arg, default in zip(binding.parameters(definition), binding.default_values(definition), strict=True)
    )
    return Signature(
        parameters=parameters,
        result=_declared(fn, definition.returns, generic, types),
        effects=effects_of(fn),
    )


def effects_of(fn: FunctionVal) -> Effects:
    """The effects of `fn` alone, without resolving its annotations, for a call that needs only what the body does."""
    names = {arg.arg for arg in binding.parameters(fn.definition)}
    effects = _effects(fn, frozenset())
    return replace(effects, reads=effects.reads & names, writes=effects.writes & names)


def _declared(fn: FunctionVal, annotation: ast.expr | None, generic: set[str], types: Mapping[str, Dtype]) -> Typed:
    if annotation is None or (isinstance(annotation, ast.Constant) and annotation.value is None):
        return None
    if (tile := tile_annotation(fn.module, annotation, types, generic)) is not None:
        return tile
    if any(isinstance(node, ast.Name) and node.id in generic for node in ast.walk(annotation)):
        return Unbound(text=ast.unparse(annotation))
    return fn.module.resolve(annotation, types)


def _effects(fn: FunctionVal, active: frozenset[ast.FunctionDef]) -> Effects:
    """The effects of `fn` and of what it calls, with the names it stores into that it does not bind itself. `active`
    holds the functions summarized above this one: a recursive call adds nothing, since capture refuses recursion."""
    definition = fn.definition
    if definition in active:
        return Effects()
    active = active | {definition}
    params = [arg.arg for arg in binding.parameters(definition)]
    own = list(_own_nodes(definition))
    local = {n.id for n in own if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    local |= {n.name for n in own if isinstance(n, ast.FunctionDef)}
    local -= set(params)  # a reassigned parameter still stands for the caller's argument before its first assignment
    aliases = _aliases(own)
    callees = {n: fn.callee(n.func.id) for n in own if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    # a store's base and an argument of a device function are no read of their contents: a callee's reads reach here
    # through `_through`, and a plain store reads nothing of the buffer it writes (an augmented one loads it first)
    passed = {arg for call, callee in callees.items() if callee is not None for arg in _arguments(call)}
    augmented = {n.target for n in own if isinstance(n, ast.AugAssign)}
    references = {
        n.value for n in own if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and n not in augmented
    } | passed
    reads = {n.id for n in own if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n not in references}
    writes: set[str] = set()
    synchronizes = raises = allocates = opaque = False
    group = ""
    for node in own:
        if isinstance(node, ast.Raise | ast.Assert):
            raises = True
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
            writes.add(node.value.id)
        elif isinstance(node, ast.Call):
            target = ast.unparse(node.func)
            synchronizes |= collective(target)
            if collective(target):
                group = max(group, group_of(target), key=GROUPS.index)
            allocates |= target == "shared_array"
            if target.startswith("atomic.") and node.args and isinstance(node.args[0], ast.Name):
                writes.add(node.args[0].id)
            if isinstance(node.func, ast.Name) and node.func.id in params:
                opaque = True
            elif (callee := callees.get(node)) is not None:
                inner = _effects(callee, active)
                reads |= _through(callee, inner.reads, node, reading=True)
                writes |= _through(callee, inner.writes, node, reading=False)
                synchronizes |= inner.synchronizes
                group = max(group, inner.group, key=GROUPS.index)
                allocates |= inner.allocates
                raises |= inner.raises
                opaque |= inner.opaque
    return Effects(
        reads=frozenset({_root(name, aliases) for name in reads} - local),
        writes=frozenset({_root(name, aliases) for name in writes} - local),
        synchronizes=synchronizes,
        group=group,
        raises=raises,
        allocates=allocates,
        opaque=opaque,
    )


def _arguments(call: ast.Call) -> list[ast.expr]:
    return [*call.args, *(keyword.value for keyword in call.keywords)]


def _through(callee: FunctionVal, names: frozenset[str], call: ast.Call, *, reading: bool) -> set[str]:
    """The caller's names a callee's `names` stand for: for each parameter among them, the names its argument carries
    (every name it reads for a read, the argument itself for a store), and a name the callee does not bind, a variable
    of an enclosing scope."""
    params = [arg.arg for arg in binding.parameters(callee.definition)]
    bound = {**dict(zip(params, call.args, strict=False)), **{k.arg: k.value for k in call.keywords if k.arg}}
    passed: set[str] = set()
    for name, arg in bound.items():
        if name not in names:
            continue
        if reading:
            passed |= {n.id for n in ast.walk(arg) if isinstance(n, ast.Name)}
        elif isinstance(arg, ast.Name):
            passed.add(arg.id)
    return passed | (names - set(params))


def _aliases(own: list[ast.AST]) -> dict[str, str]:
    """The names a plain `y = x` binds to `x`, so a store through `y` is a store through `x`."""
    return {
        node.targets[0].id: node.value.id
        for node in own
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Name)
    }


def _root(name: str, aliases: Mapping[str, str]) -> str:
    """The name `name` stands for: the one it was assigned from, followed through the aliases to the first name that is
    not one. A cycle of aliases stops at the name it returns to."""
    seen: set[str] = set()
    while name in aliases and name not in seen:
        seen.add(name)
        name = aliases[name]
    return name


def _own_nodes(fn: ast.FunctionDef) -> Iterator[ast.AST]:
    """The nodes of `fn`'s body, not those of the functions and classes it defines: those run where they are called."""
    pending: list[ast.AST] = list(fn.body)
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            pending.extend(ast.iter_child_nodes(node))
