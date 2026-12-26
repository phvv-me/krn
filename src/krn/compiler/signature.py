import ast
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING

from .._internals import operation
from .._internals.dataclass import node, value
from ..constants import SYNTAX
from . import binding
from .blocks import DeclaredTile, tile_annotation
from .dtypes import Dtype
from .source import Resolved

if TYPE_CHECKING:
    from .capture import FunctionVal

INTRINSIC_GROUPS = {
    "apple.matmul2d_m16": "warp",
    "apple.matmul2d_m16_add": "warp",
    "apple.matmul2d_m16_max_rows": "warp",
    "apple.matmul2d_m16_sum_rows": "warp",
    "block.sum": "block",
    "grid.step": "grid",
    "nv.movmatrix": "warp",
}
GROUPS = ("", *operation.Group)


def collective(name: str) -> bool:
    """Whether a call of `name` makes every thread of its group join: a collective operation, a name one prints, one the
    catalog holds, or a composed one."""
    return name in INTRINSIC_GROUPS or operation.is_collective(name)


def group_of(target: str) -> str:
    """The threads that must all reach a collective: the group its operation declares, else its warp, its block, or the
    grid of a grid or cluster operation."""
    if (declared := operation.group_named(target)) is not None:
        return declared
    if target in INTRINSIC_GROUPS:
        return INTRINSIC_GROUPS[target]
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
    type: Typed
    default: bool


@value
class Effects:
    """What a call does besides computing its result."""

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
    body = _body(definition)
    callees = {call: fn.callee(call.func.id) for call, _ in body.calls if isinstance(call.func, ast.Name)}
    passed = {arg for call, callee in callees.items() if callee is not None for arg in binding.arguments(call)}
    reads = {name.id for name in body.loads if name not in passed}
    writes, raises = set(body.stores), body.raises
    synchronizes = allocates = opaque = False
    group = ""
    for call, target in body.calls:
        synchronizes |= collective(target)
        if collective(target):
            group = max(group, group_of(target), key=GROUPS.index)
        allocates |= target == "shared_array"
        if target.startswith("atomic.") and call.args and isinstance(call.args[0], ast.Name):
            writes.add(call.args[0].id)
        if isinstance(call.func, ast.Name) and call.func.id in body.params:
            opaque = True
        elif (callee := callees.get(call)) is not None:
            inner = _effects(callee, active)
            reads |= _through(callee, inner.reads, call, reading=True)
            writes |= _through(callee, inner.writes, call, reading=False)
            synchronizes |= inner.synchronizes
            group = max(group, inner.group, key=GROUPS.index)
            allocates |= inner.allocates
            raises |= inner.raises
            opaque |= inner.opaque
    return Effects(
        reads=frozenset({_root(name, body.aliases) for name in reads} - body.local),
        writes=frozenset({_root(name, body.aliases) for name in writes} - body.local),
        synchronizes=synchronizes,
        group=group,
        raises=raises,
        allocates=allocates,
        opaque=opaque,
    )


@node
class _Body:
    """What a function does by itself, whoever calls it: the names it reads but does not store into, the names it
    stores into, its calls with the text of each callee, and whether it raises."""

    params: tuple[str, ...]
    local: frozenset[str]
    aliases: Mapping[str, str]
    loads: tuple[ast.Name, ...]
    stores: frozenset[str]
    calls: tuple[tuple[ast.Call, str], ...]
    raises: bool


@lru_cache(maxsize=SYNTAX)
def _body(definition: ast.FunctionDef) -> _Body:
    own = binding.own_nodes(definition)
    params = tuple(arg.arg for arg in binding.parameters(definition))
    names = [n for n in own if isinstance(n, ast.Name)]
    augmented = {n.target for n in own if isinstance(n, ast.AugAssign)}
    stored = [n for n in own if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)]
    written = {n.value for n in stored if n not in augmented}
    bound = {n.id for n in names if isinstance(n.ctx, ast.Store)}
    return _Body(
        params=params,
        local=frozenset(bound | {n.name for n in own if isinstance(n, ast.FunctionDef)}) - set(params),
        aliases=_aliases(own),
        loads=tuple(n for n in names if isinstance(n.ctx, ast.Load) and n not in written),
        stores=frozenset(n.value.id for n in stored if isinstance(n.value, ast.Name)),
        calls=tuple((n, ast.unparse(n.func)) for n in own if isinstance(n, ast.Call)),
        raises=any(isinstance(n, ast.Raise | ast.Assert) for n in own),
    )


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


def _aliases(own: Sequence[ast.AST]) -> dict[str, str]:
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
