import ast
import copy
from collections.abc import Collection, Iterator, Mapping, Sequence

from ..._internals import delegation, operation_source
from ...errors import CaptureError
from ...frontend.groups import block
from ...frontend.iteration import items
from ...frontend.memory import empty, empty_like, full, pipelined, zeros
from ...frontend.tensor import Tensor
from ...types import acc, f32, i32
from ..comprehension import substituted
from ..constants import PRIVATE
from ..dtypes import F32, Sketch, as_dtype, is_sketch_type
from ..ir import TensorType
from ..source import Module
from ..views import root
from .elements import Elements
from .flow import names
from .items import ItemLoops
from .loops import Agreements, allocated, filled
from .picks import Picks
from .places import located
from .shapes import Shapes
from .spreads import Spreads
from .stores import stored
from .windows import Windows

FILLS = {"ones": 1, "ones_like": 1, "zeros": 0, "zeros_like": 0}
ALLOCATING = {"empty": 1, "empty_like": 1, "full": 1, "ones": 0, "ones_like": 1, "zeros": 0, "zeros_like": 1}
NAMES: Mapping[str, Sketch] = {
    **{each.__name__: each for each in (empty, empty_like, full, items, pipelined, zeros)},
    **{"block": block, f"{PRIVATE}acc": acc, f"{PRIVATE}f32": f32, f"{PRIVATE}i32": i32},
}
OUT = "_whole"


def _allocated(call: ast.Call, module: Module, arrays: Mapping[str, TensorType]) -> TensorType:
    """What an allocation makes, of f32 where only its first store gives it a type."""
    rank, dtype = 1, F32
    match call.args[0]:
        case ast.Tuple(elts=extents):
            rank = len(extents)
        case ast.Name(id=name) | ast.Attribute(value=ast.Name(id=name), attr="shape") if name in arrays:
            rank, dtype = arrays[name].rank, arrays[name].dtype
    for each in call.keywords:
        named = arrays.get(root(each.value)) if ast.unparse(each.value).endswith(".dtype") else None
        if each.arg == "dtype" and (named or is_sketch_type(module.sketch(each.value))):
            dtype = named.dtype if named else as_dtype(module.sketch(each.value))
    return TensorType(dtype, rank)


def _allocations(
    body: Sequence[ast.stmt], module: Module, arrays: Mapping[str, TensorType]
) -> Iterator[tuple[str, TensorType]]:
    """The arrays that a kernel allocates to return them, by their names.

    A tile, as `zeros(8, 8)`, is none."""
    for statement in body:
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Call(args=[shape, *more]) as call):
                most = ALLOCATING.get(ast.unparse(call.func).removeprefix("krn."), -1)
                if name not in arrays and len(more) <= most and not is_sketch_type(module.sketch(shape)):
                    yield name, _allocated(call, module, arrays)


def _inlined(body: list[ast.stmt], arrays: Mapping[str, TensorType]) -> list[ast.stmt]:
    """`body` with the locals that name an expression over whole arrays written into its last statement.

    They stay where something else changes what they read before it reads them."""
    *before, last = body
    start = len(before)
    while start and isinstance(each := before[start - 1], ast.Assign) and isinstance(each.targets[0], ast.Name):
        start -= 1
    named: dict[str, ast.expr] = {}
    kept: list[ast.stmt] = []
    for statement in before[start:]:
        match substituted(statement, named):
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if Shapes(arrays).takes(value):
                named[name] = value
            case other if _is_changing(other, named):
                return body
            case other:
                named = {name: value for name, value in named.items() if name not in names(other, ast.Store)}
                kept.append(other)
    if not named or (isinstance(last, ast.For | ast.If | ast.While) and _is_changing(last, named)):
        return body
    return [*before[:start], *kept, Spreads(arrays).visit(substituted(last, named))]


def _is_changing(statement: ast.stmt, named: Mapping[str, ast.expr]) -> bool:
    """Whether a statement gives something that an expression of `named` reads another value."""
    stored = [each for each in ast.walk(statement) if isinstance(each, ast.Name | ast.Subscript)]
    changed = {root(each) for each in stored if isinstance(each.ctx, ast.Store)}
    return any(changed & names(value) for value in named.values())


def bind_names(called: Collection[str], module: Module) -> None:
    """Give `module` the krn object of each name that the written lines call."""
    for name in called:
        own = delegation.delegate_target(Tensor, name.removeprefix(PRIVATE)) if name.startswith(PRIVATE) else None
        bound = NAMES.get(name) if own is None else operation_source.named_function(own)
        if bound is not None and module.names.setdefault(name, bound) is not bound:
            raise CaptureError(
                None,
                f"`{name}` is bound to something else in this file, and an expression over whole arrays needs krn's",
            )


def is_placed(fn: ast.FunctionDef, module: Module) -> bool:
    """Whether a kernel names a group of threads or walks tiles, so that a thread runs its plain loops."""
    found = [module.sketch(each) for each in ast.walk(fn) if isinstance(each, ast.Name | ast.Attribute)]
    called = [f"{getattr(each, '__module__', '')}.{getattr(each, '__name__', '')}" for each in found]
    return any("frontend.groups" in name or name.rpartition(".")[2] in {"chunks", "pipelined"} for name in called)


class _Lowering:
    """Writes the statements of a kernel over whole arrays out as loops."""

    @staticmethod
    def _allocation(statement: ast.stmt) -> list[str]:
        """`zeros_like(x)` or `zeros(x.shape, dtype=T.f32)` as the `full` that a returned array starts from."""
        match statement:
            case ast.Assign(
                targets=[ast.Name(id=name)], value=ast.Call(func=function, args=[first], keywords=keywords)
            ):
                called, source = ast.unparse(function).removeprefix("krn."), ast.unparse(first)
                dtype = next((ast.unparse(each.value) for each in keywords if each.arg == "dtype"), None)
                shape = f"{source}.shape" if called.endswith("_like") else source
                if called in FILLS and (dtype or shape != source):
                    return [f"{name} = full({shape}, {FILLS[called]}, dtype={dtype or f'{source}.dtype'})"]
        return []

    def __init__(self, fn: ast.FunctionDef, module: Module, arrays: Mapping[str, TensorType], *, placed: bool) -> None:
        self.arrays, self.module, self.placed = arrays, module, placed
        self.beside = len(fn.body) > 1
        self.taken = names(fn)

    def _inside(self, statement: ast.stmt) -> ast.stmt:
        """`statement` with those over whole arrays in it lowered, where it is a plain loop or a branch."""
        match statement:
            case ast.For(iter=ast.Call(func=ast.Name(id="range"))) | ast.If() if not self.placed:
                statement.body, statement.orelse = self.lowered(statement.body), self.lowered(statement.orelse)
        return statement

    def _lines(self, statement: ast.stmt) -> list[str]:
        """The loops that a statement over whole arrays stands for, none for any other statement."""
        match statement:
            case ast.Return(value=ast.expr() as value):
                return self._returned(value)
            case ast.Assign() | ast.AugAssign():
                return stored(statement, self.arrays, beside=self.beside) or self._allocation(statement)
        return []

    def _part(self, part: ast.expr, out: str) -> tuple[list[str], str]:
        """The lines that fill the array `out` with a returned expression, and what the kernel returns for it."""
        elements = Elements(self.arrays)
        if elements.reduced(part) and not elements.extents(part):
            raise CaptureError(
                None,
                f"`{ast.unparse(part)}` is one number, and krn does not return a scalar: keep an axis for an array of "
                "one element, as `x.sum(0, keepdims=True)`, or reduce the array outside the kernel",
            )
        if not elements.takes(part):
            return [], ast.unparse(part)
        return [allocated(out, part, elements), *filled(ast.Name(out), part, elements)], out

    def _returned(self, value: ast.expr) -> list[str]:
        """The loops that a `return` of whole-array expressions stands for, none where it returns arrays."""
        parts = value.elts if isinstance(value, ast.Tuple) else [value]
        written = [self._part(part, f"{OUT}{position}") for position, part in enumerate(parts)]
        lines = [line for own, _ in written for line in own]
        return [*lines, f"return {', '.join(returned for _, returned in written)}"] if lines else []

    def _written(self, statement: ast.stmt) -> list[ast.stmt]:
        """The statements that `_lines` spells, whose names the kernel then holds."""
        tree, own = ast.parse("\n".join(self._lines(statement))), names(statement)
        if clash := (names(tree, ast.Store) - own) & self.taken:
            raise CaptureError(None, f"`{min(clash)}` is a name that an expression over whole arrays uses; rename it")
        bind_names(names(tree) - own, self.module)
        return tree.body

    def lowered(self, body: Sequence[ast.stmt]) -> list[ast.stmt]:
        """`body` with the loops that its statements stand for."""
        found: list[ast.stmt] = []
        for statement in map(self._inside, body):
            try:
                written = self._written(statement)
            except CaptureError as refusal:
                raise CaptureError(self.module.span(statement), refusal.message) from None
            found += [located(each, statement) for each in written] or [statement]
        return found


def lower_whole_arrays(fn: ast.FunctionDef, module: Module, arrays: Mapping[str, TensorType]) -> ast.FunctionDef:
    """`fn` with each statement over whole arrays written out as loops; `fn` itself where it has none.

    They are its final `return` of expressions over arrays, with the locals that name parts of them; an update in place
    as `x *= 2`; a store into every element as `out[:] = x * 2`; and an array that starts at 0 or 1. `ItemLoops` shapes
    the loops over `items`, those of the kernel's own text too."""
    spelled = Spreads(arrays).written(fn)
    placed, lowered = is_placed(spelled, module), copy.deepcopy(spelled)
    known = {**arrays, **dict(_allocations(spelled.body, module, arrays))}
    if not placed:
        ast.fix_missing_locations(Windows(spelled, known).visit(lowered))
        Picks(spelled, module, known).generic_visit(lowered)
    body = _Lowering(lowered, module, known, placed=placed).lowered(_inlined(lowered.body, known))
    loops = ItemLoops(module, arrays, known)
    if not placed:
        body = [loops.parallel(statement, body[after:]) for after, statement in enumerate(body, 1)]
        if items.__name__ in names(ast.Module(body, [])):
            bind_names([items.__name__], module)
    for statement, rest in loops.followed(body):
        loops.refuse_carried(statement, rest)
    joined = (loops.ordered(loops.joined(statement, body[after:])) for after, statement in enumerate(body, 1))
    lowered.body = Agreements(fn.body[0]).hoisted([*joined])
    return fn if ast.compare(lowered, fn) else lowered
