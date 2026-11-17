"""Schedule defaults, lane and thread rules, and rows that explain a kernel's regions, steps, routes and numerics."""

from collections.abc import Iterator

from krn._internals.dataclass import node
from krn.facts.targets import REDUCTION_WARP
from krn.runtime.settings import Settings

from ..errors import Span, TargetError
from . import ir
from .space import spelled
from .validity import children, lane_exchange, walk

MAX_THREADS = 1024
WARP = REDUCTION_WARP  # the width of a reduction warp on every target: a wave of 64 reduces as two logical warps


@node
class Defaults:
    """Historical heuristic defaults; the source study is archived in the Mainboard lake."""

    inline_limit: int = 64
    element_threads: int = 256
    tile_threads: int = 128
    unroll: int = 2  # items per thread of an `items` loop: the CUDA family scored best at 2


DEFAULTS = Defaults()


@node
class Extent:
    """The bytes a call touches in one tensor, for dependencies and the restrict variant."""

    low: int
    high: int
    write: bool

    def conflicts(self, other: Extent) -> bool:
        """True when order matters: the byte ranges overlap and one side writes (RAW, WAR or WAW)."""
        return (self.write or other.write) and max(self.low, other.low) < min(self.high, other.high)


def space_text(axis: ir.Axis) -> str:
    extents = ", ".join(spelled(value) for value in axis.extents)
    return f"{axis.grid}: items({extents})" if axis.strided else f"{axis.grid}: tile {axis.tile} of {extents}"


def valid_lanes(width: int) -> bool:
    """Whether a tile reduction can tree over `width` lanes: a power of two below the warp width or a multiple of it, so
    that no warp is part way populated."""
    return (width < WARP and width > 0 and width & (width - 1) == 0) or (width > 0 and width % WARP == 0)


def admit_whole_warps(kernel: ir.Kernel, threads: int) -> None:
    """Refuse a block of threads that ends in a partial warp under `block.sum`. The reduction reads one slot per warp,
    so the partial warp's total drops out of the sum without a sign."""
    if kernel.whole_warps is None or threads % kernel.whole_warps.lanes == 0:
        return
    lanes = kernel.whole_warps.lanes
    raise TargetError(
        f"launch threads={threads} for the block collective of `{kernel.name}`",
        kernel.whole_warps.target,
        f"a block of {threads} threads ends in a partial warp of {threads % lanes} lanes, and the collective reads "
        f"whole warps of {lanes} lanes",
        f"launch a multiple of {lanes} threads, such as {-(-threads // lanes) * lanes}",
    )


def threads(kernel: ir.Kernel, settings: Settings) -> int:
    """The inferred block before the CPU's one-thread tile default or an explicit launch.

    Only tile kernels take the smaller block: their loops stride by `blockDim`, while a kernel with `shared_array` is
    written against a block size (`shared_array(f32, 256)`), so it keeps the element default (`I`, owner rule: the
    heuristic never changes what a kernel's own text assumes)."""
    chosen = settings.schedule
    if kernel.tiled:
        return chosen.tile_threads or DEFAULTS.tile_threads
    return chosen.element_threads or DEFAULTS.element_threads


def _expressions(e: ir.Expr) -> Iterator[ir.Expr]:
    yield e
    for child in children(e):
        yield from _expressions(child)


def step_rows(kernel: ir.Kernel) -> tuple[tuple[str, str, str], ...]:
    """One row per fluent step in the order written: the method with its line and column, and how it joins the chain."""
    ends = {node.span for node in _boundaries(kernel)}
    return tuple(
        (f"step {number}", f"{step.name} at {step.span.line}:{step.span.col}", _joins(step, ends))
        for number, step in enumerate(kernel.steps, 1)
    )


def route_rows(kernel: ir.Kernel) -> tuple[tuple[str, str, str], ...]:
    """One row per operation call in capture order: the operation, its span, the route the lowering table takes for it
    (native, built or composed), and the table's own account of the call on this target."""
    return tuple(
        (f"route {number}", f"{route.name} ({route.kind}) at {route.span.line}:{route.span.col}", route.text)
        for number, route in enumerate(kernel.routes, 1)
    )


def _joins(step: ir.Step, ends: set[Span]) -> str:
    """How a step joins the chain. A step that ends the elementwise region is named by its region row, not as joined."""
    if step.name.endswith("_"):
        return "in place: stores back into its receiver"
    if step.span in ends:
        return "a region boundary: its region row gives why"
    return "joins its consumer's expression"


def _boundaries(kernel: ir.Kernel) -> list[ir.Stmt | ir.Expr]:
    """The region boundaries in evaluation order: a named binding, a matrix product, or a step that reads other
    elements."""
    found: list[ir.Stmt | ir.Expr] = []
    for statement in walk(kernel.body):
        if isinstance(statement, ir.TileAssign | ir.Accumulate):
            found.append(statement)
        found.extend(node for root in children(statement) for node in ir.boundaries(root, lane_exchange))
    return found


def region_rows(kernel: ir.Kernel) -> tuple[tuple[str, str, str], ...]:
    """One row per region boundary in evaluation order. Each ends its consumer's expression, so each row states why."""
    found = _boundaries(kernel)
    if not found:
        return (("regions", "none", "one elementwise region: every step is one expression per element"),)
    rows: list[tuple[str, str, str]] = []
    for number, item in enumerate(found, 1):
        what, why = _region(item)
        rows.append((f"region {number}", f"{what} at {item.span.line}:{item.span.col}", why))
    return tuple(rows)


def contract_row(kernel: ir.Kernel) -> tuple[str, str, str]:
    """The numeric contract the kernel froze at capture, which no setting may change afterwards."""
    contract = kernel.contract
    return (
        "contract",
        f"reproducibility {contract.reproducibility}, reduction order {contract.reduction_order}, "
        f"contraction {contract.contraction}",
        "frozen at capture: no setting changes it after the kernel is captured",
    )


def relayout_rows(kernel: ir.Kernel) -> tuple[tuple[str, str, str], ...]:
    """One row per relayout site the kernel inserts, in evaluation order: where it sits and what it moves between."""
    found = [
        node
        for statement in walk(kernel.body)
        for root in children(statement)
        for node in _expressions(root)
        if isinstance(node, ir.Relayout)
    ]
    sites = {node.span: node for node in found}  # a tile used twice inlines its relayout at each use, one site
    return tuple(
        (
            f"relayout {number}",
            f"{node.source.kind.name.lower()} to {node.layout.kind.name.lower()} at {node.span.line}:{node.span.col}",
            "moves elements between lanes through shared memory, between two barriers the relayout carries",
        )
        for number, node in enumerate(sites.values(), 1)
    )


def _region(node: ir.Stmt | ir.Expr) -> tuple[str, str]:
    """What a region boundary is, and why it ends the expression of its consumer."""
    match node:
        case ir.TileAssign(var=var):
            return f"binding of tile `{var.name}`", "stages a tile variable: one block buffer and one barrier"
        case ir.Accumulate():
            return ir.describe(node), "stages its operands: a region of its own"
        case ir.Reduce():
            return ir.describe(node), "its result is staged behind a barrier, and later steps form a new region"
        case ir.Relayout():
            return ir.describe(node), "moves elements between lanes through shared memory, so it is a region of its own"
    return ir.describe(node), "reads elements other than its own, so it needs a region of its own"
