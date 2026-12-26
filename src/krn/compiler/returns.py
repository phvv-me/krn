import ast
from collections.abc import Callable, Mapping, Sequence
from math import prod

from .._internals.dataclass import value
from ..errors import CaptureError
from .allocation import GlobalAllocation, OutputPlan
from .dtypes import Dtype
from .ir import Handle, Kernel, TensorType
from .program.syntax import leaving
from .source import Module, slice_args
from .space import Operand, evaluate

ALLOCATIONS = frozenset({"empty", "krn.empty", "empty_like", "krn.empty_like"})
RETIRED = frozenset({"memory.empty", "krn.memory.empty"})
HOST_FACTORIES = frozenset({"memory.array", "krn.memory.array"})
UNAWAITED = "is a returned array, and `submit` returns an event, which holds no array; call the kernel for its array"
UNBOUND = (
    "is a returned array, and a bound launch reuses one encoded output, so it cannot return a fresh array per call; "
    "call the kernel for each array"
)
RETURNED_ALLOCATION = (
    "`empty`, `empty_like` and `full` allocate a returned array only at the top level of a kernel body, as "
    "`out = empty(...)`, in a kernel that ends with `return out`"
)
HELPER_ALLOCATION = (
    "`empty` allocates a returned array of the entry kernel, and the return grammar checks only the kernel's own body, "
    "not a helper function; write the helper's result into an array that the kernel passes in"
)
HOST_FACTORY = (
    "`memory.array` copies host data into storage on the host and cannot run in a kernel; "
    "create the array outside the kernel and pass it in"
)
RETIRED_ALLOCATION = (
    "`memory.empty` is retired: write `out = empty(x.shape, dtype=T.f32)`, the returned array the host plans"
)
RANK_ZERO = (
    "a returned array has rank 0, and krn does not return a scalar: return a one-element vector instead, as "
    "`total = full(1, 0.0, dtype=T.f32)`, and read it on the host with `.item()`"
)
FULL_DTYPE = (
    "`full` names its element type with `dtype=`, as `full(shape, 0.0, dtype=T.f32)`, since a Python number has no "
    "element type to fill with"
)
UNCOVERED = (
    "axis {axis} of `{name}` is not covered: its index `{index}` must be a `block.tile` axis, "
    "`{index} = block.tile(...)` at the top level, or a pipelined loop over `{extent}`"
)
OTHER_STATEMENT = (
    "`{name}` is written in a statement other than `{name}[...] = ...` in loops over its own axes, a thread guard or "
    "at the top level, so some elements may be unwritten"
)
UNDER_IF = (
    "`{name}` is written under the `if` at line {line}, so the elements its condition skips stay unwritten; write "
    "the element in its `else` too, or select its value, as `{name}[i] = x[i] if x[i] > 0.0 else 0.0`"
)
WRITTEN_TWICE = (
    "`{name}[...]` is written more than once; each element has one writer, one assignment or one in each branch of an "
    "`if` and its `else`"
)

WHOLE = ":"

type Extent = int | tuple[str, int] | str


def spell(extent: Extent) -> str:
    """An extent as the source spells it: a constant, `x.shape[k]` or the arithmetic a window spells."""
    if isinstance(extent, str):
        return extent
    return str(extent) if isinstance(extent, int) else f"{extent[0]}.shape[{extent[1]}]"


def is_shape(node: ast.expr) -> bool:
    """Whether the first argument of a `full` call is a shape rather than the dtype of a register tile."""
    match node:
        case ast.Tuple() | ast.Attribute(attr="shape") | ast.Subscript(value=ast.Attribute(attr="shape")):
            return True
        case ast.Constant(value=int(size)):
            return not isinstance(size, bool)
    return False


def refuse_unawaited(kernel: Kernel) -> None:
    """Refuse an event launch of a kernel that returns an array: an event cannot carry the array to its awaiter."""
    if kernel.outputs:
        raise CaptureError(kernel.span, f"`{kernel.outputs[0].name}` {UNAWAITED}")


def refuse_unbound(kernel: Kernel) -> None:
    """Refuse a bound launch of a kernel that returns an array: its encoded output is reused by every call."""
    if kernel.outputs:
        raise CaptureError(kernel.span, f"`{kernel.outputs[0].name}` {UNBOUND}")


def plan_output(handle: Handle, arguments: Mapping[str, Operand], *, target: str) -> OutputPlan:
    """The host allocation of one returned array for one launch: its shape read from the arguments, and the value it
    starts at when `full` names one."""
    shape = tuple(evaluate(extent, arguments) for extent in handle.shape)
    elements = prod(shape)
    covered = None if handle.fill is not None else elements
    allocation = GlobalAllocation(shape=shape, dtype=handle.dtype, capacity=None, target=target, covered=covered)
    return OutputPlan(name=handle.name, allocation=allocation, fill=handle.fill)


@value
class ReturnedArray:
    """One array the kernel returns, as the grammar admits it."""

    name: str
    shape: tuple[Extent, ...]
    dtype: Dtype | None
    fill: bool | int | float | None = None
    simt: bool = False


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
        """Refuse the first rule the body breaks and return the arrays it returns, in return order. A body that
        allocates nothing returns no array this grammar covers, so the empty tuple."""
        if retired := [n for n in ast.walk(self.fn) if isinstance(n, ast.Call) and self.callee(n) in RETIRED]:
            raise self.error(retired[0], RETIRED_ALLOCATION)
        allocations = self.allocations()
        if not allocations:
            return ()
        if not isinstance(self.fn.body[-1], ast.Return):
            name, call = next(iter(allocations.items()))
            raise self.error(
                call, f"`{name}` is allocated but not returned; a kernel ends with `return {', '.join(allocations)}`"
            )
        names = self.returned()
        if len(set(names)) < len(names):
            raise self.error(self.fn.body[-1], "a name is returned more than once; a returned array has one name")
        if stranger := [name for name in names if name not in allocations and name not in self.tensors]:
            raise self.error(
                self.fn.body[-1],
                f"`{stranger[0]}` is returned but is neither a tensor parameter nor an array the kernel allocates with "
                "empty, empty_like or full",
            )
        if unreturned := [name for name in allocations if name not in names]:
            ending = ", ".join(allocations)
            raise self.error(
                allocations[unreturned[0]],
                f"`{unreturned[0]}` is allocated but not returned; a kernel ends with `return {ending}`",
            )
        return tuple(self.array(name, allocations[name]) for name in names if name in allocations)

    def handed(self) -> tuple[str, ...]:
        """The names the final `return` gives when one is a tensor parameter; else none.
        The call hands that parameter back as it was passed, and every other name is an array the kernel allocates."""
        match self.fn.body[-1]:
            case ast.Return(value=ast.Name(id=name)):
                names = [name]
            case ast.Return(value=ast.Tuple(elts=elements)):
                names = [e.id for e in elements if isinstance(e, ast.Name)]
                names = names if len(names) == len(elements) else []
            case _:
                names = []
        allocated = self.allocations()
        known = all(name in self.tensors or name in allocated for name in names)
        return tuple(names) if known and any(name in self.tensors for name in names) else ()

    def allocations(self) -> dict[str, ast.Call]:
        """The arrays the body allocates, each by its top-level `name = empty(...)`, `empty_like(...)` or shaped
        `full`."""
        found: dict[str, ast.Call] = {}
        for statement in self.fn.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Call() as call) if self.allocates(call):
                    if name in found:
                        raise self.error(
                            statement, f"`{name}` is allocated more than once; a returned array has one name"
                        )
                    found[name] = call
        placed = {id(call) for call in found.values()}
        for node in ast.walk(self.fn):
            if isinstance(node, ast.Call) and self.allocates(node) and id(node) not in placed:
                raise self.error(node, "`empty` must be bound to a name at the top level, as `out = empty(...)`")
        return found

    def allocates(self, call: ast.Call) -> bool:
        """Whether the call allocates a returned array: `empty`, `empty_like`, or `full` with a shape first."""
        match self.callee(call):
            case "empty" | "empty_like":
                return True
            case "full":
                return bool(call.args) and is_shape(call.args[0])
        return False

    def returned(self) -> list[str]:
        """The names the final `return` gives, in order: `return out`, or `return out, other` for several."""
        last = self.fn.body[-1]
        match last:
            case ast.Return(value=ast.Name(id=name)):
                return [name]
            case ast.Return(value=ast.Tuple(elts=elements)) if all(isinstance(e, ast.Name) for e in elements):
                return [e.id for e in elements if isinstance(e, ast.Name)]
        raise self.error(
            last, "a kernel that allocates an array ends with `return out`, or `return out, other` for several"
        )

    def array(self, name: str, call: ast.Call) -> ReturnedArray:
        """Check one returned array: its binding, its shape and element type, and how its elements are written."""
        self.check_binding(name)
        shape = self.shape_of(call)
        dtype = self.element_type(call)
        if self.callee(call) == "full":
            return ReturnedArray(name=name, shape=shape, dtype=dtype, fill=self.fill_of(call))
        simt = self.cover(name, call, shape)
        return ReturnedArray(name=name, shape=shape, dtype=dtype, simt=simt)

    def check_binding(self, name: str) -> None:
        """A returned array has one name, and no parameter it reads is rebound, which would change its shape."""
        if len(bound := self.stored({name})) > 1:
            raise self.error(bound[1], f"`{name}` is bound more than once; a returned array has one name")
        if rebound := self.stored(self.tensors):
            raise self.error(
                rebound[0],
                f"`{rebound[0].id}` is rebound, so the shape `{name}` was allocated with may no longer be its shape",
            )

    def shape_of(self, call: ast.Call) -> tuple[Extent, ...]:
        """The shape of the array the call allocates, one extent per axis, each read from input metadata."""
        if self.callee(call) == "empty_like":
            return self.axes(self.like(call))
        if not call.args:
            raise self.error(call, "`empty` takes its shape first: `empty(x.shape, dtype=T.f32)`")
        shape = call.args[0]
        match shape:
            case ast.Tuple(elts=elements):
                extents = tuple(self.extent(element) for element in elements)
            case ast.Attribute(attr="shape", value=ast.Name(id=param)) if param in self.tensors:
                extents = self.axes(param)
            case _:
                extents = (self.extent(shape),)
        if not extents:
            raise self.error(shape, RANK_ZERO)
        return extents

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
            "the shape of a returned array must come from input metadata (`x.shape`, `x.shape[k]` or a constant), "
            f"not `{ast.unparse(node)}`: its size must be known before launch",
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
        first typed store gives. A `full` array names its type, since nothing stores into it first."""
        callee = self.callee(call)
        spelled = next((keyword.value for keyword in call.keywords if keyword.arg == "dtype"), None)
        position = 2 if callee == "full" else 1
        if spelled is None and len(call.args) > position:
            spelled = call.args[position]
        if spelled is None:
            match callee:
                case "empty_like":
                    return self.tensors[self.like(call)].dtype
                case "full":
                    raise self.error(call, FULL_DTYPE)
            return None
        dtype = self.dtype_of(spelled)
        if dtype.lane is not None or not (dtype.standard or dtype.one_per_byte) or dtype.is_py:
            raise self.error(
                spelled,
                f"a returned array needs a concrete byte-addressable element type, got {dtype}; packed and sub-byte "
                "element types are not admitted until their physical store is",
            )
        return dtype

    def fill_of(self, call: ast.Call) -> bool | int | float:
        """The Python number a `full` array starts at, which the host writes before the launch."""
        if len(call.args) < 2:
            raise self.error(call, "`full` fills with a Python number: `full(shape, 0.0, dtype=T.f32)`")
        node = call.args[1]
        match node:
            case ast.Constant(value=bool() | int() | float() as number):
                return number
            case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=int() | float() as number)):
                return -number
        raise self.error(node, f"`full` fills with a Python number literal, got `{ast.unparse(node)}`")

    def cover(self, name: str, call: ast.Call, shape: tuple[Extent, ...]) -> bool:
        """Every element of `name` is written once, by one statement, and each axis is covered by one rule. Returns
        whether the store is the thread-guard form, which the launch sizes one thread per element for."""
        stores = self.stores(self.fn, name)
        if not stores:
            raise self.error(call, f"`{name}` is never written; write each element in a loop over `{spell(shape[0])}`")
        store = stores[0]
        self.check_updates(name, stores)
        containers = self.placement(name, stores)
        index = self.indices(name, store, shape)
        if other := [each for each in stores if self.indices(name, each, shape) != index]:
            raise self.error(other[0], f"`{name}` is written at `{', '.join(index)}` in the other branch of its `if`")
        axes, simt = self.covered_by(name, containers, index, shape)
        tiles = self.block_tiles()
        for k, var in enumerate(index):
            if k not in axes and var != WHOLE and tiles.get(var) != k:
                raise self.error(store, UNCOVERED.format(axis=k, name=name, index=var, extent=spell(shape[k])))
        self.check_exits(name, containers[:1])
        self.check_uses(name, stores)
        return simt

    def placement(self, name: str, stores: Sequence[ast.Subscript]) -> list[ast.For | ast.If]:
        """The loops, or the one guard, around the statement that writes each element, outermost first."""
        if (writer := self.writer(name, len(stores))) is None:
            raise self.error(stores[-1], (OTHER_STATEMENT if len(stores) == 1 else WRITTEN_TWICE).format(name=name))
        found = self.path(self.fn.body, writer)
        if found is not None and (len(found) == 1 or all(isinstance(holder, ast.For) for holder in found)):
            return found
        if guard := self.guard_of(writer):
            raise self.error(stores[0], UNDER_IF.format(name=name, line=guard.lineno))
        raise self.error(stores[0], OTHER_STATEMENT.format(name=name))

    def writer(self, name: str, count: int) -> ast.stmt | None:
        """The one statement that holds all `count` stores into `name` and writes its element once.

        It is an assignment, or an `if` whose two branches each write the element."""
        return next(
            (
                node
                for node in ast.walk(self.fn)
                if isinstance(node, ast.Assign | ast.If)
                and len(self.stores(node, name)) == count
                and self.writes_once([node], name)
            ),
            None,
        )

    def writes_once(self, body: Sequence[ast.stmt], name: str) -> bool:
        """Whether every path through `body` writes an element of `name` exactly once."""
        match [statement for statement in body if self.stores(statement, name)]:
            case [ast.Assign()]:
                return True
            case [ast.If(body=taken, orelse=other)]:
                return self.writes_once(taken, name) and self.writes_once(other, name)
        return False

    def path(self, body: Sequence[ast.stmt], writer: ast.stmt) -> list[ast.For | ast.If] | None:
        """The loops and guards of `body` that hold `writer`, outermost first, None where something else does."""
        for statement in body:
            if statement is writer:
                return []
            if isinstance(statement, ast.For | ast.If) and (inner := self.path(statement.body, writer)) is not None:
                return [statement, *inner]
        return None

    def guard_of(self, writer: ast.stmt) -> ast.If | None:
        """The innermost `if` whose body holds `writer`, or None when no `if` does."""
        guards = [n for n in ast.walk(self.fn) if isinstance(n, ast.If) and n is not writer]
        return max((n for n in guards if writer in ast.walk(n)), key=lambda n: n.lineno, default=None)

    def indices(self, name: str, store: ast.Subscript, shape: tuple[Extent, ...]) -> list[str]:
        """The index of each axis in the store: a plain name bound once, or `:` for an axis that a row fills."""
        elements = slice_args(store.slice)
        if len(elements) > len(shape):
            raise self.error(
                store, f"`{name}` has rank {len(shape)}, so it is written at {len(shape)} indices, not {len(elements)}"
            )
        spelled = [ast.unparse(each) for each in elements] + [WHOLE] * (len(shape) - len(elements))
        names = [each for each in spelled if each != WHOLE]
        if not all(map(str.isidentifier, names)) or len(set(names)) != len(names):
            raise self.error(
                store,
                f"`{name}` is written at its own axes, each by one plain name or whole, as `{name}[i, j]` or "
                f"`{name}[i, :]`",
            )
        return spelled

    def covered_by(
        self, name: str, containers: Sequence[ast.For | ast.If], index: list[str], shape: tuple[Extent, ...]
    ) -> tuple[list[int], bool]:
        """The axes that the loops or the guard around the store cover, and whether it is the thread guard."""
        axes: list[int] = []
        for container in containers:
            if container.orelse:
                raise self.error(container.orelse[0], f"`{name}` is written in a loop or guard with an else branch")
            if isinstance(container, ast.If):
                return [self.thread_guard(name, container, index, shape)], True
            axes += self.loop_axes(name, container, index, shape, inner=container is not containers[0])
        return axes, False

    def loop_axes(
        self, name: str, loop: ast.For, index: list[str], shape: tuple[Extent, ...], *, inner: bool
    ) -> list[int]:
        """The axes of `name` one loop around its store covers, each by an index over its whole extent."""
        kinds = ("range",) if inner else ("items", "pipelined", "chunks")
        if not isinstance(loop.iter, ast.Call) or (kind := self.callee(loop.iter)) not in kinds:
            raise self.error(
                loop,
                f"`{name}` is written in a loop that is neither `items(n)` nor `pipelined(n, tile)` over one of its "
                "axes, nor a `range(n)` inside one: a plain loop is not parallel, so write `for i in items(x)` and "
                "read `x[i]` for the value",
            )
        targets = loop.target.elts if isinstance(loop.target, ast.Tuple) else [loop.target]
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        counts = loop.iter.args if kind in ("items", "range") else loop.iter.args[:1]
        extents = self.loop_extents(name, counts, shape)
        if extents == ["1"] and {*index} == {WHOLE}:
            return []
        if counts and isinstance(counts[0], ast.Name):
            extents = extents[: len(names)]
        if len(names) != len(targets) or len(names) != len(extents) or not set(names) <= set(index):
            raise self.error(
                loop, f"`{name}` is written at `{', '.join(index)}`, not the item `{ast.unparse(loop.target)}`"
            )
        axes = [index.index(var) for var in names]
        for var, extent, axis, target in zip(names, extents, axes, targets, strict=True):
            if extent != spell(shape[axis]):
                raise self.error(
                    target,
                    f"the loop over `{var}` must cover the output extent `{spell(shape[axis])}` of `{name}`, not "
                    f"`{extent}`",
                )
            self.check_loop_index(var, loop)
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

    def thread_guard(self, name: str, guard: ast.If, index: list[str], shape: tuple[Extent, ...]) -> int:
        """The SIMT form: `i = grid.thread_rank()` at the top level, then one guard `if i < n:` around the store, with
        `n` the extent of the rank-one array. Its launch takes one thread per element, so the guard keeps the tail
        away."""
        var = self.thread_index()
        if var is None:
            raise self.error(
                guard, f"`{name}` is written under a guard, which needs `i = grid.thread_rank()` at the top level"
            )
        match guard.test:
            case ast.Compare(left=ast.Name(id=left), ops=[ast.Lt()], comparators=[bound]) if left == var:
                if len(shape) != 1 or ast.unparse(bound) != spell(shape[0]):
                    extent = spell(shape[0]) if len(shape) == 1 else "n"
                    raise self.error(
                        bound,
                        f"the guard must be `{var} < {extent}`, the extent of `{name}`, so each element has one thread",
                    )
            case _:
                raise self.error(
                    guard.test,
                    f"`{name}` is written under a guard, so it must be `if {var} < {spell(shape[0])}:`, the extent of "
                    f"`{name}`; write each element in `for i in items(n):` for any other shape",
                )
        if index != [var]:
            raise self.error(guard, f"`{name}` is written at `{', '.join(index)}`, not the thread `{var}`")
        self.check_loop_index(var, guard)
        return 0

    def check_loop_index(self, var: str, loop: ast.For | ast.If) -> None:
        """The index of an items or pipelined loop, or the thread of a guard, is not reassigned in its body, so each
        element has one owner."""
        for node in (n for statement in loop.body for n in ast.walk(statement)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == var:
                raise self.error(node, f"the index `{var}` is reassigned in its loop, so an element may have no owner")

    def thread_index(self) -> str | None:
        """The name bound at the top level to `grid.thread_rank()`, which a SIMT guard tests."""
        for statement in self.fn.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=var)], value=ast.Call() as call) if (
                    self.callee(call) == "grid.thread_rank"
                ):
                    return var
        return None

    def block_tiles(self) -> dict[str, int]:
        """The names bound at the top level to `block.tile(...)`, each with its position in the axes it unpacks."""
        found: dict[str, int] = {}
        for statement in self.fn.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Call() as call) if (
                    self.callee(call) == "block.tile"
                ):
                    found[name] = 0
                case ast.Assign(targets=[ast.Tuple(elts=names)], value=ast.Call() as call) if (
                    self.callee(call) == "block.tile"
                ):
                    found |= {element.id: k for k, element in enumerate(names) if isinstance(element, ast.Name)}
        return found

    def check_exits(self, name: str, outermost: Sequence[ast.For | ast.If]) -> None:
        """Nothing in the loop or guard that writes `name` may leave it early, which would skip elements."""
        for node in (n for container in outermost for statement in container.body for n in leaving(statement)):
            kind = type(node).__name__.lower()
            raise self.error(
                node,
                f"`{kind}` ends the loop or guard that writes `{name}` early, so some elements may be unwritten",
            )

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

    def check_updates(self, name: str, stores: Sequence[ast.Subscript]) -> None:
        """An update as `out[i] += 1` would read an element of `name` before it is written."""
        for node in ast.walk(self.fn):
            if isinstance(node, ast.AugAssign) and node.target in stores:
                raise self.error(node, f"`{name}[...] ...=` reads the element before it is written; assign with `=`")

    def check_uses(self, name: str, stores: Sequence[ast.Subscript]) -> None:
        """An uninitialized array is only written by its stores and then returned.

        Until then a read would see garbage, and an alias could write an element that no item owns. Its shape and its
        type are known before."""
        allowed = {store.value for store in stores}.union(*map(self.allowed_uses, ast.walk(self.fn)))
        for node in ast.walk(self.fn):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id == name
                and node not in allowed
            ):
                raise self.error(
                    node,
                    f"`{name}` is read or aliased, but its storage is uninitialized until each item writes it; "
                    f"the only uses of `{name}` are its item writes and `return {name}`",
                )

    def callee(self, call: ast.Call) -> str:
        """The name a call is spelled with, without the `krn.` package prefix."""
        return ast.unparse(call.func).removeprefix("krn.")

    def error(self, node: ast.AST, message: str) -> CaptureError:
        return CaptureError(self.module.span(node), message)

    def stored(self, names: Mapping[str, TensorType] | set[str] | frozenset[str]) -> list[ast.Name]:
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
