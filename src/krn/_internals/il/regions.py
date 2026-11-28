"""Regions, functions and the kernel: the containers of operations, and how to walk them.

A `Region` holds region arguments (a loop's index and carried values) and operations in order. A region that yields
values ends in a terminator (`Yield`, `Condition`, `Return`). A `Kernel` is the unit every pass takes and returns: the
entry body, its launch, and the IL functions its `call`s name.
"""

from collections.abc import Callable, Iterator
from dataclasses import field, replace
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from ..dataclass import node
from .types import Stage, Type
from .values import Value

if TYPE_CHECKING:
    from ...compiler.contract import NumericContract
    from ...compiler.ir import Kernel as CapturedKernel
    from ...errors import Span
    from .ops import Op


@node
class Region:
    """Arguments and operations. `args` are defined on entry; each operation's results are defined after it."""

    args: tuple[Value, ...] = ()
    ops: tuple[Op, ...] = ()

    def __iter__(self) -> Iterator[Op]:
        return iter(self.ops)


@node
class Launch:
    """The grid (in blocks) and the block (in threads), one to three values each. Each is defined in the kernel's
    top-level region from the parameters and constants alone, so the host can evaluate it."""

    grid: tuple[Value, ...]
    block: tuple[Value, ...]


class Inline(StrEnum):
    AUTO = auto()
    ALWAYS = auto()
    NEVER = auto()


@node
class Function:
    """An operation body or helper, captured once and called: `call name(args)`."""

    name: str
    params: tuple[Value, ...]
    results: tuple[Type, ...]
    body: Region
    inline: Inline = Inline.AUTO


@node
class Decision:
    """What a pass chose and why, for `explain()`: `pass_name` chose `what` because `why`. `value` is the choice itself
    (a route such as `mma` or `fma`) where `what` names the question."""

    pass_name: str
    what: str
    why: str
    span: Span | None = None
    value: str = ""


@node
class Workspace:
    """Global scratch the launcher allocates and every launch of the kernel shares (a grid barrier splits the kernel
    into launches): `ptr` is defined on entry like a parameter, and `count` is the number of elements, a value defined
    in the top-level region from the grid and the arguments."""

    ptr: Value
    count: Value


@node
class Kernel:
    """One kernel at one stage.

    `params` are in launch-ABI order and list runtime values only: a constant keyed by value is an `argument` constant
    in the body, not a parameter (ruling 2). A tensor arrives flattened (a pointer, then its extents, strides and offset
    as integer parameters); the parameter names are the ABI names. `origin` is the captured kernel the bridge read, kept
    for the ABI, spaces and errors. A `Barrier(DEVICE)` stands at the top level of `body` only, and the legal stage
    splits the kernel into launches there.
    """

    name: str
    stage: Stage
    params: tuple[Value, ...]
    launch: Launch
    body: Region
    functions: tuple[Function, ...] = ()
    target: str | None = None
    contract: NumericContract | None = None
    decisions: tuple[Decision, ...] = ()
    workspaces: tuple[Workspace, ...] = ()
    origin: CapturedKernel | None = field(default=None, compare=False, repr=False)
    dynamic_shared: int = 0  # the extern shared bytes a launch requests beyond the `alloc_shared` arrays

    def function(self, name: str) -> Function:
        for function in self.functions:
            if function.name == name:
                return function
        raise KeyError(f"{self.name} has no IL function {name!r}; it has {[f.name for f in self.functions]}")


def walk(region: Region) -> Iterator[Op]:
    """Every operation of a region in order, each region operation before the operations of its own regions."""
    for op in region.ops:
        yield op
        for inner in op.regions():
            yield from walk(inner)


def kernel_ops(kernel: Kernel) -> Iterator[Op]:
    """Every operation of the kernel and of its functions."""
    yield from walk(kernel.body)
    for function in kernel.functions:
        yield from walk(function.body)


def values_of(kernel: Kernel) -> Iterator[Value]:
    """Every value a kernel defines: parameters, workspaces, region arguments and results."""
    yield from kernel.params
    yield from (w.ptr for w in kernel.workspaces)
    yield from _region_values(kernel.body)
    for function in kernel.functions:
        yield from function.params
        yield from _region_values(function.body)


def _region_values(region: Region) -> Iterator[Value]:
    yield from region.args
    for op in region.ops:
        yield from op.results
        for inner in op.regions():
            yield from _region_values(inner)


def defs(kernel: Kernel) -> dict[Value, Op | None]:
    """The operation that defines each result (None for parameters and region arguments), over the kernel and its
    functions."""
    table: dict[Value, Op | None] = dict.fromkeys(values_of(kernel))
    for op in kernel_ops(kernel):
        for result in op.results:
            table[result] = op
    return table


def uses(kernel: Kernel) -> dict[Value, list[Op]]:
    """The operations that read each value as an operand."""
    table: dict[Value, list[Op]] = {}
    for op in kernel_ops(kernel):
        for operand in op.operands():
            table.setdefault(operand, []).append(op)
    return table


def max_id(kernel: Kernel) -> int:
    """The largest value id the kernel uses, so a builder can continue the numbering."""
    return max((v.id for v in values_of(kernel)), default=-1)


def remap_region(region: Region, mapper: Callable[[Value], Value]) -> Region:
    """The region with `mapper` applied to every value it defines or reads, in order of first appearance."""
    args = tuple(map(mapper, region.args))
    ops = tuple(op.remap(mapper) for op in region.ops)
    return Region(args, ops)


def canonicalize(kernel: Kernel) -> Kernel:
    """The same kernel with value ids renumbered 0, 1, 2 ... in definition order, so equal programs compare equal."""
    table: dict[Value, Value] = {}

    def renumber(value: Value) -> Value:
        if value not in table:
            table[value] = Value(len(table), value.type, value.name)
        return table[value]

    params = tuple(map(renumber, kernel.params))
    pointers = tuple(renumber(w.ptr) for w in kernel.workspaces)
    body = remap_region(kernel.body, renumber)  # the launch and the counts are defined in the body: look them up after
    launch = Launch(tuple(map(renumber, kernel.launch.grid)), tuple(map(renumber, kernel.launch.block)))
    workspaces = tuple(Workspace(ptr, renumber(w.count)) for ptr, w in zip(pointers, kernel.workspaces, strict=True))
    functions = tuple(
        replace(
            f,
            params=tuple(map(renumber, f.params)),
            body=remap_region(f.body, renumber),
        )
        for f in kernel.functions
    )
    return replace(kernel, params=params, launch=launch, body=body, workspaces=workspaces, functions=functions)


@node
class Dispatches:
    """The legal stage's form of a kernel that a grid barrier split: `launches` run in order, each a complete legal
    `Kernel` whose own `workspaces` name the shared scratch. Workspaces with the same parameter name are one buffer,
    allocated once by the launcher with the largest `count` any launch asks for. One launch is a one-element list."""

    name: str
    launches: tuple[Kernel, ...]
