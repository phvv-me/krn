import ast
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from math import prod

from .._internals.dataclass import value
from ..errors import CaptureError
from .dtypes import Dtype
from .ir import Handle, TensorType
from .program.syntax import leaving
from .source import Module, slice_args
from .space import Operand, evaluate

ALLOCATIONS = frozenset({"empty", "krn.empty", "empty_like", "krn.empty_like"})
RETURNED_ALLOCATION = (
    "`empty` and `empty_like` allocate an array that the kernel returns: write `out = empty(...)` at the top level of "
    "the kernel, not in a helper, and end with `return out`"
)
UNWRITTEN = (
    "`{name}` may keep elements that nothing writes: store each of its elements once, as `{name}[i, j] = ...` in loops "
    "over its own axes or a tile of `block.tile`, or in both branches of an `if`"
)
WHOLE = ":"

type Extent = int | tuple[str, int] | str


def spell(extent: Extent) -> str:
    """An extent as the source spells it: a constant, `x.shape[k]` or the arithmetic a window spells."""
    if isinstance(extent, str):
        return extent
    return str(extent) if isinstance(extent, int) else f"{extent[0]}.shape[{extent[1]}]"


@value
class OutputPlan:
    """The host allocation of one returned array, planned before the launch that fills it."""

    name: str
    shape: tuple[int, ...]
    dtype: Dtype

    @property
    def zero_work(self) -> bool:
        """An array of no element allocates no bytes and runs no kernel."""
        return prod(self.shape) == 0


def plan_output(handle: Handle, arguments: Mapping[str, Operand]) -> OutputPlan:
    """The host allocation of one returned array for one launch, its shape read from the arguments."""
    shape = tuple(evaluate(extent, arguments) for extent in handle.shape)
    if any(extent < 0 for extent in shape):
        raise CaptureError(handle.shape[0].span, f"the returned array `{handle.name}` would have the shape {shape}")
    return OutputPlan(name=handle.name, shape=shape, dtype=handle.dtype)


@value
class ReturnedArray:
    """One array the kernel returns, as the grammar admits it."""

    name: str
    shape: tuple[Extent, ...]
    dtype: Dtype | None


class ReturnGrammar:
    """Check the entry kernel `fn` against the return grammar before its body is captured."""

    def __init__(
        self,
        module: Module,
        fn: ast.FunctionDef,
        tensors: Mapping[str, TensorType],
        dtype_of: Callable[[ast.expr], Dtype],
    ) -> None:
        self.module, self.fn, self.tensors, self.dtype_of = module, fn, tensors, dtype_of

    def check(self) -> tuple[ReturnedArray, ...]:
        """The arrays that the body allocates and returns, in return order; refuses one with an element unwritten."""
        if not (allocations := self.allocations):
            return ()
        names = self.returned()
        known = allocations.keys() | self.tensors.keys()
        if len(set(names)) < len(names) or not allocations.keys() <= set(names) <= known:
            raise self.error(
                self.fn.body[-1],
                f"a kernel that allocates an array ends with `return {', '.join(allocations)}`: each array it "
                "allocates once, and beside them only its own tensor parameters",
            )
        return tuple(self.array(name, allocations[name]) for name in names if name in allocations)

    def handed(self) -> tuple[str, ...]:
        """The names the final `return` gives when one is a tensor parameter; else none.
        The call hands that parameter back as it was passed, and every other name is an array the kernel allocates."""
        names, allocated = self.returned(), self.allocations
        known = all(name in self.tensors or name in allocated for name in names)
        return tuple(names) if known and any(name in self.tensors for name in names) else ()

    @cached_property
    def allocations(self) -> dict[str, ast.Call]:
        """The arrays the body allocates, each by its top-level `name = empty(...)` or `empty_like(...)`."""
        found: dict[str, ast.Call] = {}
        for statement in self.fn.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Call() as call) if self.allocates(call):
                    found.setdefault(name, call)
        for node in ast.walk(self.fn):
            if isinstance(node, ast.Call) and self.allocates(node) and node not in found.values():
                raise self.error(node, RETURNED_ALLOCATION)
        return found

    def allocates(self, call: ast.Call) -> bool:
        return self.callee(call) in ALLOCATIONS

    def returned(self) -> list[str]:
        """The names the final `return` gives, in order; none where it gives anything else."""
        match self.fn.body[-1]:
            case ast.Return(value=ast.Name(id=name)):
                return [name]
            case ast.Return(value=ast.Tuple(elts=elements)) if all(isinstance(e, ast.Name) for e in elements):
                return [e.id for e in elements if isinstance(e, ast.Name)]
        return []

    def array(self, name: str, call: ast.Call) -> ReturnedArray:
        """Check one returned array: its binding, its shape and element type, and how its elements are written."""
        if rebound := self.stored({name})[1:] or self.stored(self.tensors):
            raise self.error(
                rebound[0], f"`{rebound[0].id}` is bound again, and `{name}` needs one name and one shape: rename it"
            )
        shape = self.shape_of(call)
        returned = ReturnedArray(name=name, shape=shape, dtype=self.element_type(call))
        self.cover(name, call, shape)
        return returned

    def shape_of(self, call: ast.Call) -> tuple[Extent, ...]:
        """The shape of the array the call allocates, one extent per axis, each read from input metadata."""
        if self.callee(call) == "empty_like":
            return self.axes(self.like(call))
        match call.args[:1]:
            case [ast.Tuple(elts=[_, *_] as elements)]:
                return tuple(self.extent(element) for element in elements)
            case [ast.Attribute(attr="shape", value=ast.Name(id=param))] if param in self.tensors:
                return self.axes(param)
            case [size]:
                return (self.extent(size),)
        raise self.error(call, "`empty` takes its shape first: `empty(x.shape, dtype=T.f32)`")

    def named_extents(self) -> dict[str, Extent]:
        """The names bound once at the top level to an extent: `n = x.shape[0]` and `rows, cols = x.shape`."""
        found: dict[str, Extent] = {}
        for statement in self.fn.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=source) if (
                    extent := self.metadata(source)
                ) is not None:
                    found[name] = extent
                case ast.Assign(
                    targets=[ast.Tuple(elts=names)], value=ast.Attribute(attr="shape", value=ast.Name(id=param))
                ) if param in self.tensors and len(names) == self.tensors[param].rank:
                    found |= {e.id: (param, axis) for axis, e in enumerate(names) if isinstance(e, ast.Name)}
        return {name: extent for name, extent in found.items() if len(self.stored({name})) == 1}

    def metadata(self, node: ast.expr) -> Extent | None:
        """The extent that `x.shape[k]` or `len(x)` of a tensor parameter names, None for anything else."""
        match node:
            case ast.Call(func=ast.Name("len"), args=[ast.Name(id=param)], keywords=[]) if param in self.tensors:
                return (param, 0)
            case ast.Subscript(value=ast.Attribute(attr="shape", value=ast.Name(id=param)), slice=index) if (
                param in self.tensors
            ):
                rank = self.tensors[param].rank
                match index:
                    case ast.Constant(value=int(axis)) if 0 <= axis < rank:
                        return (param, axis)
                    case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=int(back))) if 0 < back <= rank:
                        return (param, rank - back)
        return None

    def spelled(self, node: ast.expr) -> str:
        """An expression as the source spells it, and an extent one way however it is written."""
        named = self.named_extents().get(node.id) if isinstance(node, ast.Name) else self.metadata(node)
        return ast.unparse(node) if named is None else spell(named)

    def sized(self, node: ast.expr) -> ast.expr:
        """A part of the arithmetic of an extent, itself an extent."""
        return ast.parse(spell(self.extent(node)), mode="eval").body

    def extent(self, node: ast.expr) -> Extent:
        """One extent of a returned array: a constant, `x.shape[k]` of a tensor parameter or a name bound to one, the
        only forms known before launch."""
        if (known := self.metadata(node)) is not None:
            return known
        match node:
            case ast.Constant(value=int(size)) if not isinstance(size, bool) and size >= 0:
                return size
            case ast.Name(id=name) if name in (named := self.named_extents()):
                return named[name]
            case ast.BinOp(left=left, op=op, right=right):
                return ast.unparse(ast.BinOp(self.sized(left), op, self.sized(right)))
            case ast.Call(func=function, args=[left, right]) if self.callee(node) in ("min", "max"):
                return ast.unparse(ast.Call(function, [self.sized(left), self.sized(right)], []))
        raise self.error(
            node,
            f"`{ast.unparse(node)}` is no size known before the launch: give a returned array the shape of an input, "
            "as `x.shape` or `x.shape[k]`, or a constant",
        )

    def axes(self, param: str) -> tuple[Extent, ...]:
        """Every axis of the tensor parameter `param`, as extents."""
        return tuple((param, axis) for axis in range(self.tensors[param].rank))

    def like(self, call: ast.Call) -> str:
        """The tensor parameter that `empty_like` takes its shape and element type from."""
        match call.args[:1]:
            case [ast.Name(id=param)] if param in self.tensors:
                return param
        raise self.error(call, "`empty_like` takes a parameter array, as `empty_like(x)`; `empty(shape)` takes a shape")

    def element_type(self, call: ast.Call) -> Dtype | None:
        """The element type the call names, else the one it takes from its input (`empty_like`), else None, which the
        first typed store gives."""
        named = [*call.args[1:2], *(keyword.value for keyword in call.keywords if keyword.arg == "dtype")]
        if not named:
            return self.tensors[self.like(call)].dtype if self.callee(call) == "empty_like" else None
        dtype = self.dtype_of(named[0])
        if dtype.lane is not None or not (dtype.standard or dtype.one_per_byte) or dtype.is_py:
            raise self.error(named[0], f"a returned array holds elements of whole bytes, not {dtype}")
        return dtype

    def cover(self, name: str, call: ast.Call, shape: tuple[Extent, ...]) -> None:
        """Refuse `name` unless one statement writes each of its elements once, in loops over its own axes or in a tile
        that `block.tile` lays over them."""
        stores = self.stores(self.fn, name)
        self.check_uses(name, stores)
        loops = self.placement(name, stores)
        if loops is None:
            raise self.error(stores[-1] if stores else call, UNWRITTEN.format(name=name))
        index = self.indices(name, stores[0], shape)
        axes = [axis for loop in loops for axis in self.loop_axes(name, loop, index, shape, inner=loop is not loops[0])]
        tiles = self.block_tiles()
        whole = all(k in axes or var == WHOLE or tiles.get(var) == k for k, var in enumerate(index))
        if not whole or any(self.indices(name, each, shape) != index for each in stores):
            raise self.error(stores[-1], UNWRITTEN.format(name=name))
        for node in (n for loop in loops[:1] for statement in loop.body for n in leaving(statement)):
            raise self.error(
                node, f"`{ast.unparse(node)}` leaves the loop that writes `{name}`, so elements stay unwritten"
            )

    def block_tiles(self) -> dict[str, int]:
        """The names bound at the top level to `block.tile(...)`, each with its position in the axes it unpacks."""
        found: dict[str, int] = {}
        for statement in self.fn.body:
            match statement:
                case ast.Assign(targets=[target], value=ast.Call() as call) if self.callee(call) == "block.tile":
                    names = target.elts if isinstance(target, ast.Tuple) else [target]
                    found |= {each.id: axis for axis, each in enumerate(names) if isinstance(each, ast.Name)}
        return found

    def placement(self, name: str, stores: Sequence[ast.Subscript]) -> list[ast.For] | None:
        """The loops around the one statement that holds all `stores` into `name` and writes its element once.

        It is an assignment, or an `if` whose two branches each write the element."""
        for node in ast.walk(self.fn):
            held = isinstance(node, ast.Assign | ast.If) and len(self.stores(node, name)) == len(stores)
            if stores and held and self.writes_once([node], name):
                return self.path(self.fn.body, node)
        return None

    def writes_once(self, body: Sequence[ast.stmt], name: str) -> bool:
        """Whether every path through `body` writes an element of `name` exactly once."""
        match [statement for statement in body if self.stores(statement, name)]:
            case [ast.Assign()]:
                return True
            case [ast.If(body=taken, orelse=other)]:
                return self.writes_once(taken, name) and self.writes_once(other, name)
        return False

    def path(self, body: Sequence[ast.stmt], writer: ast.stmt) -> list[ast.For] | None:
        """The loops of `body` that hold `writer`, outermost first, None where something else does."""
        for statement in body:
            if statement is writer:
                return []
            if (
                isinstance(statement, ast.For)
                and not statement.orelse
                and (inner := self.path(statement.body, writer)) is not None
            ):
                return [statement, *inner]
        return None

    def indices(self, name: str, store: ast.Subscript, shape: tuple[Extent, ...]) -> list[str]:
        """The index of each axis in the store: a plain name bound once, or `:` for an axis that a row fills."""
        elements = slice_args(store.slice)
        spelled = [ast.unparse(each) for each in elements] + [WHOLE] * (len(shape) - len(elements))
        names = [each for each in spelled if each != WHOLE]
        if len(spelled) > len(shape) or not all(map(str.isidentifier, names)) or len(set(names)) != len(names):
            raise self.error(
                store,
                f"`{name}` is written at its own {len(shape)} axes, each by one plain name or whole, as "
                f"`{name}[i, j]` or `{name}[i, :]`",
            )
        return spelled

    def loop_axes(
        self, name: str, loop: ast.For, index: list[str], shape: tuple[Extent, ...], *, inner: bool
    ) -> list[int]:
        """The axes of `name` one loop around its store covers, each by an index over its whole extent."""
        kind = "range" if inner else "items"
        if not isinstance(loop.iter, ast.Call) or self.callee(loop.iter) != kind:
            raise self.error(
                loop,
                f"`{name}` is written in a loop that is neither `items(n)` over one of its axes nor a `range(n)` "
                "inside one: write `for i in items(x)` and read `x[i]` for the value",
            )
        targets = loop.target.elts if isinstance(loop.target, ast.Tuple) else [loop.target]
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        counts = loop.iter.args
        extents = self.loop_extents(name, counts, shape)
        if counts and isinstance(counts[0], ast.Name):
            extents = extents[: len(names)]
        if len(names) != len(targets) or len(names) != len(extents) or not set(names) <= set(index):
            raise self.error(
                loop, f"`{name}` is written at `{', '.join(index)}`, not the item `{ast.unparse(loop.target)}`"
            )
        axes = [index.index(var) for var in names]
        for var, extent, axis in zip(names, extents, axes, strict=True):
            if extent != spell(shape[axis]):
                raise self.error(
                    loop, f"the loop over `{var}` covers `{extent}`, not the extent `{spell(shape[axis])}` of `{name}`"
                )
        for node in (n for statement in loop.body for n in ast.walk(statement)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in names:
                raise self.error(
                    node, f"the index `{node.id}` is reassigned in its loop, so an element may have no owner"
                )
        return axes

    def loop_extents(self, name: str, counts: list[ast.expr], shape: Sequence[Extent]) -> list[str]:
        """What each index of a loop runs over, as the source spells it.

        One tensor stands for all of its axes, of which a loop with fewer names takes the first."""
        match counts:
            case [ast.Name(id=over)] if over == name:
                return [spell(extent) for extent in shape]
            case [ast.Name(id=over)] if over in self.tensors:
                return [spell(extent) for extent in self.axes(over)]
        own = {f"{name}.shape[{axis}]": spell(extent) for axis, extent in enumerate(shape)}
        return [own.get(text, text) for text in map(self.spelled, counts)]

    def allowed_uses(self, node: ast.AST) -> list[ast.expr]:
        """The expressions `node` may name an uninitialized array in: what it returns, measures or loops over."""
        match node:
            case ast.Return(value=ast.Tuple(elts=held)):
                return held
            case ast.Attribute(value=held, attr="shape" | "dtype"):
                return [held]
            case ast.Return(value=ast.Name() as held):
                return [held]
            case ast.Call(args=[ast.Name() as held]) if self.callee(node) == "items":
                return [held]
        return []

    def check_uses(self, name: str, stores: Sequence[ast.Subscript]) -> None:
        """An uninitialized array is only written by its stores and then returned: a read would see garbage, and an
        alias could write an element that no item owns. Its shape and its type are known before."""
        allowed = {store.value for store in stores}.union(*map(self.allowed_uses, ast.walk(self.fn)))
        for node in ast.walk(self.fn):
            read = isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id == name
            if (read and node not in allowed) or (isinstance(node, ast.AugAssign) and node.target in stores):
                raise self.error(
                    node,
                    f"`{name}` is read or aliased before each item has written it: store its elements with `=`, then "
                    f"`return {name}`",
                )

    def callee(self, call: ast.Call) -> str:
        """The name a call is spelled with, without the `krn.` package prefix."""
        return ast.unparse(call.func).removeprefix("krn.")

    def error(self, node: ast.AST, message: str) -> CaptureError:
        return CaptureError(self.module.span(node), message)

    def stored(self, names: Mapping[str, TensorType] | set[str]) -> list[ast.Name]:
        """Every name in the kernel body that is assigned and listed in `names`."""
        return [
            n for n in ast.walk(self.fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in names
        ]

    def stores(self, node: ast.AST, name: str) -> list[ast.Subscript]:
        return [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.Subscript)
            and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name)
            and n.value.id == name
        ]
