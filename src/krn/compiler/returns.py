"""The return grammar: the kernel body shapes that may return arrays, and the rule each other shape breaks.

    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i] + 2
    return out

The host allocates each returned array before the launch, with a shape read from validated input metadata (`x.shape`,
`x.shape[k]` or a constant), so its size is known before the launch. `empty(shape, dtype=...)` and
`empty_like(x, dtype=...)` leave the array uninitialized, and `full(shape, value, dtype=...)` starts it at a Python
number, so a launch may write part of it or accumulate into it with atomics. An uninitialized array has each element
written once: every axis is covered by exactly one of four rules, and the array's one store is what the rules check.

- items: a top-level `for i in items(n):` over a rank-one array's extent `n`, which stores `out[i]` in its body.
- thread: a top-level `i = grid.thread_rank()` and the guard `if i < n:` around `out[i]`, for a rank-one array. The
  launch takes one thread per element.
- pipelined: a top-level `for c in pipelined(n, tile):` whose body stores `out[..., c, ...]`, with `n` the extent of
  that axis.
- block: a top-level `r = block.tile(size)`, or `r, c = block.tile(a, b)`, whose name indexes the axis. The grid of
  blocks follows the axis extent.

The store sits directly in the body of its items, pipelined or thread loop, or at the top level, so no branch can skip
an element. An uninitialized array is never read or aliased, since its storage is undefined until it is written. Its
element type is concrete and byte-addressable, since packed and sub-byte stores wait for the physical store that owns
them. Rank zero is refused: a one-element vector stands in for a scalar, read on the host with `.item()`.

Vocabulary: `empty`, `empty_like` and `full` are the host-planned storage of a returned array, and only this grammar may
use them in a kernel body. `memory.array` copies host data into initialized storage on the host; a zero-copy view of
foreign memory is `from_dlpack`. `global.array` cannot exist, because `global` is a Python keyword.
"""

import ast
from collections.abc import Callable, Mapping
from math import prod

from krn._internals.dataclass import value

from ..errors import CaptureError
from .allocation import GlobalAllocation, OutputPlan
from .dtypes import Dtype
from .ir import Handle, Kernel, TensorType
from .source import Module
from .space import Operand, evaluate

ALLOCATIONS = frozenset({"empty", "krn.empty", "empty_like", "krn.empty_like"})
RETIRED = frozenset({"memory.empty", "krn.memory.empty"})
HOST_FACTORIES = frozenset({"memory.array", "krn.memory.array"})
EXITS = (ast.Break, ast.Continue, ast.Return, ast.While)
UNALLOCATED = (
    "is a returned array, and the {target} launch does not allocate returned arrays yet (return-allocation); write the "
    "result into an explicit output array"
)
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
    "`{name}` is written in a statement other than `{name}[...] = ...` directly in its items(n) loop, pipelined loop, "
    "thread guard or at the top level, so some elements may be unwritten"
)
UNDER_IF = (
    "`{name}` is written under the `if` at line {line}, so the elements its condition skips stay unwritten; write "
    "every element and select its value, as `{name}[i] = x[i] if x[i] > 0.0 else 0.0`"
)

type Extent = int | tuple[str, int]  # a constant, or axis `axis` of the input array `param`, as `(param, axis)`


def spell(extent: Extent) -> str:
    """An extent as the source spells it: a constant, or `x.shape[k]`."""
    return str(extent) if isinstance(extent, int) else f"{extent[0]}.shape[{extent[1]}]"


def is_shape(node: ast.expr) -> bool:
    """Whether the first argument of a `full` call is a shape rather than the dtype of a register tile."""
    match node:
        case ast.Tuple() | ast.Attribute(attr="shape") | ast.Subscript(value=ast.Attribute(attr="shape")):
            return True
        case ast.Constant(value=int(size)):
            return not isinstance(size, bool)
    return False


def refuse_unallocated(kernel: Kernel, target: str) -> None:
    """Refuse a kernel that returns an array on a target whose launch does not allocate one yet (return-allocation)."""
    if kernel.outputs:
        raise CaptureError(kernel.span, f"`{kernel.outputs[0].name}` {UNALLOCATED.format(target=target)}")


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
    starts at when `full` names one.

    arguments: the declared arguments by parameter name. An uninitialized array must be covered by the launch, which the
    grammar checks before capture.
    """
    shape = tuple(evaluate(extent, arguments) for extent in handle.shape)
    elements = prod(shape)
    covered = None if handle.fill is not None else elements
    allocation = GlobalAllocation(shape=shape, dtype=handle.dtype, capacity=None, target=target, covered=covered)
    return OutputPlan(name=handle.name, allocation=allocation, fill=handle.fill)


@value
class ReturnedArray:
    """One array the kernel returns, as the grammar admits it.

    name: its local name. shape: one extent per axis, the shape the host allocates it with. dtype: the element type,
    which `empty_like` takes from its input and a `dtype=` names, else None: the first typed store gives it. fill: the
    Python number a `full` array starts at, or None for an uninitialized array. simt: one thread per element writes it.
    """

    name: str
    shape: tuple[Extent, ...]
    dtype: Dtype | None
    fill: bool | int | float | None = None
    simt: bool = False


class ReturnGrammar:
    """Check the entry kernel `fn` against the return grammar before its body is captured.

    tensors: the tensor parameters by name, with the rank and element type that `empty_like` and the shapes read.
    dtype_of: the number type a `dtype=` argument names.
    """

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
        if stranger := [name for name in names if name not in allocations]:
            raise self.error(
                self.fn.body[-1],
                f"`{stranger[0]}` is returned but not allocated by the kernel, so it is a parameter or a local: a "
                "kernel returns the arrays it allocates with empty, empty_like or full",
            )
        if unreturned := [name for name in allocations if name not in names]:
            ending = ", ".join(allocations)
            raise self.error(
                allocations[unreturned[0]],
                f"`{unreturned[0]}` is allocated but not returned; a kernel ends with `return {ending}`",
            )
        return tuple(self.array(name, allocations[name]) for name in names)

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

    def extent(self, node: ast.expr) -> Extent:
        """One extent of a returned array: a constant, or `x.shape[k]` of a tensor parameter, the only forms known
        before launch."""
        match node:
            case ast.Constant(value=int(size)) if not isinstance(size, bool) and size >= 0:
                return size
            case ast.Subscript(
                value=ast.Attribute(attr="shape", value=ast.Name(id=param)), slice=ast.Constant(value=int(axis))
            ) if param in self.tensors and 0 <= axis < self.tensors[param].rank:
                return (param, axis)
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
        """Every element of `name` is written once, by its one store, and each axis is covered by one rule. Returns
        whether the store is the thread-guard form, which the launch sizes one thread per element for."""
        stores = self.stores(self.fn, name)
        if not stores:
            raise self.error(call, f"`{name}` is never written; write each element in a loop over `{spell(shape[0])}`")
        if len(stores) > 1:
            raise self.error(stores[1], f"`{name}[...]` is written more than once; each element has one writer")
        store = stores[0]
        container = self.placement(name, store)
        index = self.indices(name, store, shape)
        axis, simt = self.covered_by(name, container, index, shape)
        tiles = self.block_tiles()
        for k, var in enumerate(index):
            if k != axis and tiles.get(var) != k:
                raise self.error(store, UNCOVERED.format(axis=k, name=name, index=var, extent=spell(shape[k])))
        self.check_exits(name, container)
        self.check_uses(name, store)
        return simt

    def placement(self, name: str, store: ast.Subscript) -> ast.For | ast.If | None:
        """The loop or guard that directly holds the store's statement, or None when the store is at the top level."""
        for node in ast.walk(self.fn):
            if isinstance(node, ast.AugAssign) and node.target is store:
                raise self.error(node, f"`{name}[...] ...=` reads the element before it is written; assign with `=`")
        assign = next(
            (n for n in ast.walk(self.fn) if isinstance(n, ast.Assign) and any(t is store for t in n.targets)), None
        )
        if assign is None:
            raise self.error(store, OTHER_STATEMENT.format(name=name))
        for statement in self.fn.body:
            if statement is assign:
                return None
            if isinstance(statement, ast.For | ast.If) and any(child is assign for child in statement.body):
                return statement
        if guard := self.guard_of(assign):
            raise self.error(store, UNDER_IF.format(name=name, line=guard.lineno))
        raise self.error(store, OTHER_STATEMENT.format(name=name))

    def guard_of(self, assign: ast.Assign) -> ast.If | None:
        """The innermost `if` whose body holds `assign`, or None when no `if` does."""
        holders = [n for n in ast.walk(self.fn) if isinstance(n, ast.If) and any(c is assign for c in ast.walk(n))]
        return max(holders, key=lambda n: n.lineno, default=None)

    def indices(self, name: str, store: ast.Subscript, shape: tuple[Extent, ...]) -> list[str]:
        """The index names of the store, one per axis, each a plain name bound once."""
        slice_node = store.slice
        elements = slice_node.elts if isinstance(slice_node, ast.Tuple) else [slice_node]
        if len(elements) != len(shape):
            raise self.error(
                store, f"`{name}` has rank {len(shape)}, so it is written at {len(shape)} indices, not {len(elements)}"
            )
        names = [element.id for element in elements if isinstance(element, ast.Name)]
        if len(names) != len(elements) or len(set(names)) != len(names):
            raise self.error(store, f"`{name}` is written at its own axes, each by one plain name, as `{name}[i, j]`")
        return names

    def covered_by(
        self, name: str, container: ast.For | ast.If | None, index: list[str], shape: tuple[Extent, ...]
    ) -> tuple[int | None, bool]:
        """The axis that the loop or guard around the store covers, and whether it is the thread-guard form."""
        if container is None:
            return None, False
        if container.orelse:
            raise self.error(container.orelse[0], f"`{name}` is written in a loop or guard with an else branch")
        if isinstance(container, ast.If):
            return self.thread_guard(name, container, index, shape), True
        if not (isinstance(container.target, ast.Name) and isinstance(container.iter, ast.Call)):
            raise self.error(container, OTHER_STATEMENT.format(name=name))
        var, iterator = container.target.id, container.iter
        match self.callee(iterator), iterator.args[:1]:
            case "items", [count]:
                if len(shape) != 1:
                    raise self.error(
                        iterator,
                        f"items(n) covers one axis, and `{name}` has rank {len(shape)}: cover each axis with "
                        "`block.tile`, or pipelined(n, tile) over one",
                    )
                if ast.unparse(count) != spell(shape[0]):
                    raise self.error(
                        count,
                        f"items(n) must cover the output extent `{spell(shape[0])}`, not `{ast.unparse(count)}`",
                    )
                if index[0] != var:
                    raise self.error(container, f"`{name}` is written at `{index[0]}`, not the item `{var}`")
                self.check_loop_index(var, container)
                return 0, False
            case "pipelined" | "chunks", [count, *_] if var in index:
                axis = index.index(var)
                if ast.unparse(count) != spell(shape[axis]):
                    raise self.error(
                        count,
                        f"pipelined(n, tile) must cover the output extent `{spell(shape[axis])}` of `{name}`, not "
                        f"`{ast.unparse(count)}`",
                    )
                self.check_loop_index(var, container)
                return axis, False
        raise self.error(
            container,
            f"`{name}` is written in a loop that is neither `items(n)` nor `pipelined(n, tile)` over one of its axes",
        )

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

    def check_exits(self, name: str, container: ast.For | ast.If | None) -> None:
        """Nothing in the loop or guard that writes `name` may leave it early, which would skip elements."""
        if container is None:
            return
        for node in (n for statement in container.body for n in ast.walk(statement)):
            if isinstance(node, EXITS):
                kind = type(node).__name__.lower()
                raise self.error(
                    node,
                    f"`{kind}` ends the loop or guard that writes `{name}` early, so some elements may be unwritten",
                )

    def check_uses(self, name: str, store: ast.Subscript) -> None:
        """An uninitialized array is only written by its store and then returned: its storage is undefined until then,
        so a read would see garbage and an alias could write an element that no item owns."""
        allowed = {id(store.value)}
        for node in ast.walk(self.fn):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Name | ast.Tuple):
                allowed |= {id(e) for e in (node.value.elts if isinstance(node.value, ast.Tuple) else [node.value])}
        for node in ast.walk(self.fn):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id == name
                and id(node) not in allowed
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
