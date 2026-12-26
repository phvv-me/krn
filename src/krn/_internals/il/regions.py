from collections.abc import Callable, Iterator
from dataclasses import field
from typing import TYPE_CHECKING

from ...trees import Tree
from ..constants import GRID_FOLDED, ROWS_ON_GRID
from ..dataclass import node
from .types import Stage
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


@node
class Decision:
    """What a pass chose and why, for `explain()`: `pass_name` chose `what` because `why`. `value` is the choice itself
    (a route such as `mma` or `fma`) where `what` names the question."""

    pass_name: str
    what: str
    why: str
    span: Span | None = None
    value: str = ""
    tree: Tree | None = None


@node
class Workspace:
    """Global scratch the launcher allocates and every launch of the kernel shares (a grid barrier splits the kernel
    into launches): `ptr` is defined on entry like a parameter, and `count` is the number of elements, a value defined
    in the top-level region from the grid and the arguments."""

    ptr: Value
    count: Value


@node
class Kernel:
    """One kernel at one stage."""

    name: str
    stage: Stage
    params: tuple[Value, ...]
    launch: Launch
    body: Region
    target: str | None = None
    contract: NumericContract | None = None
    decisions: tuple[Decision, ...] = ()
    workspaces: tuple[Workspace, ...] = ()
    origin: CapturedKernel | None = field(default=None, compare=False, repr=False)

    @property
    def owns_grid(self) -> bool:
        """Whether a call launches the blocks `launch` counts here, not those the launcher planned."""
        decided = {(each.pass_name, each.what) for each in self.decisions}
        return not decided.isdisjoint((("chunks", ROWS_ON_GRID), ("grid", GRID_FOLDED)))

    def written(self, span: Span | None) -> str:
        """The key a receipt gives the tree of a reduction written at `span`.

        Its line counts from the kernel's own where both are in one file, so an edit above the kernel keeps every
        key. Receipts kept on December 1 named file lines, and one line added above `layer_norm` a day later failed
        all of them."""
        if span is None:
            return ""
        if self.origin is not None and span.file == self.origin.span.file:
            return f"+{span.line - self.origin.span.line}:{span.col}"
        return f"{span.line}:{span.col}"


def walk(region: Region) -> Iterator[Op]:
    """Every operation of a region in order, each region operation before the operations of its own regions."""
    for op in region.ops:
        yield op
        for inner in op.regions():
            yield from walk(inner)


def without_unread(region: Region, read: set[int], *, may_go: Callable[[Op], bool]) -> Region:
    """`region` without the operations that `may_go` and whose results nothing reads.

    The walk goes backwards. `read` holds the ids of the values read elsewhere, and takes those that the operations kept
    here read."""
    kept = []
    for op in reversed(region.ops):
        if op.results and read.isdisjoint(result.id for result in op.results) and may_go(op):
            continue
        read.update(value.id for value in op.operands())
        kept.append(op.map_regions(lambda inner: without_unread(inner, read, may_go=may_go)))
    return Region(region.args, tuple(reversed(kept)))


def values_of(kernel: Kernel) -> Iterator[Value]:
    """Every value a kernel defines: parameters, workspaces, region arguments and results."""
    yield from kernel.params
    yield from (w.ptr for w in kernel.workspaces)
    yield from region_values(kernel.body)


def region_values(region: Region) -> Iterator[Value]:
    yield from region.args
    for op in region.ops:
        yield from op.results
        for inner in op.regions():
            yield from region_values(inner)


def defs(kernel: Kernel) -> dict[Value, Op | None]:
    """The operation that defines each result, and None for parameters and region arguments."""
    table: dict[Value, Op | None] = dict.fromkeys(values_of(kernel))
    for op in walk(kernel.body):
        for result in op.results:
            table[result] = op
    return table


def uses(kernel: Kernel) -> dict[Value, list[Op]]:
    """The operations that read each value as an operand."""
    table: dict[Value, list[Op]] = {}
    for op in walk(kernel.body):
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


@node
class Dispatches:
    """The legal stage's form of a kernel that a grid barrier split: `launches` run in order, each a complete legal
    `Kernel` whose own `workspaces` name the shared scratch."""

    name: str
    launches: tuple[Kernel, ...]
