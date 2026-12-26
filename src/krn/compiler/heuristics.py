from collections import Counter
from pathlib import Path

from .._internals.dataclass import node
from ..constants import TILE_SIDE
from ..errors import Span, TargetError
from ..facts.targets import REDUCTION_WARP, Target
from ..runtime.settings import Settings
from . import ir
from .contract import ReductionOrder
from .space import nested, spelled
from .validity import children, lane_exchange, walk

ELEMENT_THREADS = 256
SHOWN_PLACES = 3
TILE_THREADS = 128
WARP = REDUCTION_WARP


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


def threads(kernel: ir.Kernel, settings: Settings, target: Target) -> int:
    """The inferred block before the CPU's one-thread tile default or an explicit launch."""
    chosen = settings.schedule
    if kernel.tiled:
        return chosen.tile_threads or min(TILE_THREADS, _group_a_part(kernel, target))
    return chosen.element_threads or ELEMENT_THREADS


def _group_a_part(kernel: ir.Kernel, target: Target) -> int:
    """The threads that put one group of lanes on each 32x32 part of the kernel's largest product.

    That is what a unit of whole tiles takes (an Apple M5's): with more groups than parts the product runs on 8x8
    blocks. A 32x32 tile gave 26 TOPS on 128 threads and 110 on 32 (M5 Ultra, 2,048 a side, 2026-12-22). A kernel with
    no such product asks for no fewer than the default."""
    taken = target.tensor_ops if kernel.contract.reduction_order is ReductionOrder.ROUTINE else frozenset()
    units = {(str(lhs), str(rhs)) for lhs, rhs, _ in taken}
    shapes = [
        (made.lhs.shape[0], made.rhs.shape[1])
        for made in walk(kernel.body)
        if isinstance(made, ir.Accumulate) and (str(made.lhs.dtype), str(made.rhs.dtype)) in units
    ]
    if not shapes or any(side % TILE_SIDE for shape in shapes for side in shape):
        return TILE_THREADS
    return WARP * max(rows * columns for rows, columns in shapes) // TILE_SIDE**2


def step_rows(kernel: ir.Kernel) -> tuple[tuple[str, str, str], ...]:
    """One row per fluent step in the order written: the method with its line and column, and how it joins the chain."""
    ends = {node.span for node in _boundaries(kernel)}
    return tuple(
        (f"step {number}", f"{step.name} at {step.span.line}:{step.span.col}", _joins(step, ends))
        for number, step in enumerate(kernel.steps, 1)
    )


def route_rows(kernel: ir.Kernel) -> tuple[tuple[str, str, str], ...]:
    """One row per function the kernel calls, in the order of their first calls: the function, the route the lowering
    table takes for it (native, built or composed), where it is called, and the table's own account of it on this
    target."""
    calls: dict[tuple[str, str, str], Counter[str]] = {}
    for route in kernel.routes:
        calls.setdefault((route.name, route.kind, route.text), Counter())[_place(route.span, kernel.span)] += 1
    return tuple(
        (f"route {number}", f"{name} ({kind}) at {_places(found)}", text)
        for number, ((name, kind, text), found) in enumerate(calls.items(), 1)
    )


def _place(span: Span, home: Span) -> str:
    """The line and column of `span`, with its file's name where that is not the kernel's."""
    where = f"{span.line}:{span.col}"
    return where if span.file == home.file else f"{Path(span.file).name}:{where}"


def _places(found: Counter[str]) -> str:
    """The first places of the calls, and how many calls there are where that is more than one."""
    named = ", ".join(list(found)[:SHOWN_PLACES]) + (", ..." if len(found) > SHOWN_PLACES else "")
    return named if found.total() == 1 else f"{named} ({found.total()} calls)"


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
        for node in nested(root)
        if isinstance(node, ir.Relayout)
    ]
    sites = {node.span: node for node in found}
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
