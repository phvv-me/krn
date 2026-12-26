import logging
from collections import Counter
from collections.abc import Hashable, Mapping
from dataclasses import replace
from functools import cached_property
from math import prod
from typing import TYPE_CHECKING

from ...backends.lowered import Phase
from ...compiler.choice import CompilerChoice
from ...compiler.ir import TensorType
from ...compiler.performance import warn_once
from ...compiler.timing import BuildTime, measure
from ...errors import FormNotImplemented, PerformanceWarning
from ...facts.targets import CPU, Target
from ...frontend.geometry import Blocks
from ...runtime.settings import current_settings
from ...trees import pinned
from .. import il
from ..constants import GRID_FOLDED
from ..dataclass import value
from ..il.banks import Banks
from ..il.bridge import bridge
from ..il.legal import legalize, spells_directly
from ..il.passes.chunks import ChunkPass
from ..il.passes.collectives import CollectivesPass
from ..il.passes.constants import ConstantsPass
from ..il.passes.folds import FoldsPass
from ..il.passes.gather import GatherPass
from ..il.passes.grid import GridPass
from ..il.passes.groups import GroupsPass
from ..il.passes.matrix import MatrixPass
from ..il.passes.offsets import OffsetsPass
from ..il.passes.rows import RowsPass
from ..il.passes.runs import RunsPass
from ..il.passes.shares import SharesPass
from ..il.passes.speculate import SpeculatePass
from ..il.passes.tiles import TilesPass
from ..il.passes.widths import WidthsPass
from ..il.print import print_module
from ..il.raises import Raises
from ..il.size import crowding, outgrows_group, row_bucket
from ..il.steps import Steps

if TYPE_CHECKING:
    from ...backends import Backend
    from ...backends.lowered import Lowered
    from ...compiler.dtypes import Dtype
    from ...compiler.ir import Kernel as IrKernel
    from ...debug import SourceMap
    from ...frontend.geometry import Geometry
    from ..il.llvm.module import Module

log = logging.getLogger(__name__)


@value
class Trace:
    """What one build left for `explain()`: the kernel at the planned stage, and the choices legalization made.

    most_threads: the most threads a launch of the plan may have, 0 for any number.
    sized: whether the kernel works on whole rows, so that a plan of it serves some sizes alone (`size_classes`)."""

    planned: il.Kernel
    instructions: tuple[il.Decision, ...] = ()
    most_threads: int = 0
    sized: bool = False

    @property
    def decision_rows(self) -> tuple[tuple[str, str, str], ...]:
        """What each pass chose, as the (what, value, why) rows `explain()` shows, with the pass where a choice has no
        value."""
        return tuple((each.what, each.value or each.pass_name, each.why) for each in self.compiler_choices)

    @property
    def trees(self) -> tuple[tuple[str, str, str], ...]:
        """The order of each reduction the passes built, as (the reduction, where it is written, its tree)."""
        return tuple(
            (each.what, self.planned.written(each.span), str(each.tree))
            for each in self.planned.decisions
            if each.tree is not None
        )

    @cached_property
    def compiler_choices(self) -> tuple[CompilerChoice, ...]:
        return tuple(
            CompilerChoice(entry.pass_name, entry.what, entry.why, entry.value, entry.span)
            for entry in (*self.planned.decisions, *self.instructions)
        )

    @cached_property
    def source_map(self) -> SourceMap:
        from ...debug import SourceMap

        return SourceMap.collect((op.span, op.head) for op in il.walk(self.planned.body))

    @property
    def planned_text(self) -> str:
        """The planned kernel as IL text, formatted when `explain()` asks, so a launch pays nothing for it."""
        return il.format_kernel(self.planned)


def printed(legal: il.Kernel, target: Target, lanes: int, *, lineinfo: bool = False, debug: bool = False) -> Module:
    """The module of the legal kernel `legal` launched with `lanes` threads per block, which a backend's `lower_legal`
    turns into its `Lowered`. The line tables and the debug form are the backend's to ask for."""
    return print_module(legal, target, lanes, lineinfo=lineinfo, debug=debug)


def lowered(
    ir: IrKernel,
    backend: Backend,
    target: Target,
    geometry: Geometry,
    threads: int,
    values: Mapping[str, int | float] | None = None,
    pins: frozenset[str] = frozenset(),
    scalars: Mapping[str, int | float] | None = None,
    grid_limits: tuple[int, int, int] | None = None,
    most_threads: int = 0,
    times: list[BuildTime] | None = None,
    *,
    named: bool = False,
) -> tuple[Lowered, Trace]:
    """The lowering of the checked kernel `ir` that a launch runs and `krn.debug.emit` shows, and what the passes left
    for `explain()`. `threads` is the threads per block of `geometry`, which the call `named` or krn inferred, and
    `most_threads` the most a launch of the plan has in all. A form no pass builds yet raises `FormNotImplemented` with
    the refusal that names it."""
    context = il.Context(
        target=target,
        geometry=geometry,
        threads=threads,
        trees=pinned(),
        facts=ir.facts,
        most_threads=most_threads,
        named=named,
    )
    steps = Steps.of(ir.name)
    try:
        kernel = steps("bridge", measure(times, "bridge", bridge, ir, context))
        sized = any(isinstance(op, il.ops.For) for op in il.walk(kernel.body)) or any(
            isinstance(v.type, il.TileType) for op in il.walk(kernel.body) for v in op.results
        )
        for each in (
            ConstantsPass(values or {}, pins),
            RowsPass(),
            FoldsPass(),
            ChunkPass(scalars),
            SharesPass(scalars),
            MatrixPass(),
            TilesPass(),
            CollectivesPass(spells_directly(target)),
            GridPass(scalars, grid_limits),
            RunsPass(),
            SpeculatePass(),
            GatherPass(),
            WidthsPass(),
            OffsetsPass(),
            GroupsPass(scalars),
        ):
            kernel = steps(each.name, measure(times, each.name, each.run, kernel, context))
            context = context.launching(kernel)
        planned = steps("planned", measure(times, "planned", _planned, kernel, target))
        legal = steps("legal", measure(times, "legal", legalize, planned, context))
        launches = legal.launches if isinstance(legal, il.Dispatches) else (legal,)
        lowered_kernel = measure(times, "emit", _printed_launches, ir, backend, target, geometry, launches)
    except il.Refusal as refused:
        steps.refused(str(refused))
        raise FormNotImplemented(
            None, f"{ir.name} on {target.arch}: {refused}. krn does not build this form yet; it comes later."
        ) from None
    instructions = tuple(entry for launch in launches for entry in launch.decisions if entry.pass_name == "legalize")
    if not isinstance(target, CPU):
        instructions += _casts(ir, target, launches)
    trace = Trace(planned=planned, instructions=instructions, most_threads=most_threads, sized=sized)
    return lowered_kernel, trace


def _casts(ir: IrKernel, target: Target, launches: tuple[il.Kernel, ...]) -> tuple[il.Decision, ...]:
    """Count numeric conversions left in legal IL, once per static operation."""
    counts: Counter[tuple[Dtype, Dtype]] = Counter()
    sites = {}
    for launch in launches:
        constants = set()
        for op in il.walk(launch.body):
            if isinstance(op, il.ops.Const):
                constants.update(op.results)
            elif isinstance(op, il.ops.Cast) and op.kind != il.CastKind.BITCAST and op.x not in constants:
                src, dst = il.element(op.x.type), il.element(op.results[0].type)
                if src == dst or (src.is_int and dst.is_int and src.bits == dst.bits):
                    continue
                counts[src, dst] += 1
                sites.setdefault((src, dst), op.span or ir.span)
    if not counts:
        return ()
    total = counts.total()
    pairs = counts.most_common()
    detail = ", ".join(f"{n} {src} to {dst}" for (src, dst), n in pairs)
    site = sites[pairs[0][0]]
    limit = current_settings().warn.max_casts
    if total > limit:
        warn_once(
            ir.name,
            target.arch,
            "casts",
            f"{total} numeric casts in legal IL exceed the limit of {limit} ({detail}). "
            "Reuse converted values or align operand and accumulator types.",
            PerformanceWarning,
            site,
            ir.span,
        )
    return (il.Decision("casts", "numeric casts", detail, site, str(total)),)


def _planned(kernel: il.Kernel, target: Target) -> il.Kernel:
    """The kernel the passes left, as the planned stage: the verifier of that stage decides whether it is one, and names
    the first node that does not belong, and the block-shared bytes of the whole kernel against `target`. Each
    block-shared access whose lanes meet one bank more than once, and each raise site, kept or removed, adds a decision
    `explain()` shows."""
    candidate = replace(kernel, stage=il.Stage.PLANNED)
    il.verify.planned(candidate, target)
    found = (*Banks(candidate, target).decisions(), *Raises(candidate).decisions())
    return replace(candidate, decisions=(*candidate.decisions, *found))


def _printed_launches(
    ir: IrKernel, backend: Backend, target: Target, geometry: Geometry, launches: tuple[il.Kernel, ...]
) -> Lowered:
    """The lowering of the legal `launches` of one kernel (a grid barrier splits a kernel into several, which run in
    order and share workspaces). One launch with no workspace is the kernel as it is."""
    declared = _launch_ir(ir, launches[0])
    if len(launches) == 1 and not launches[0].workspaces:
        lowered = backend.lower_legal(replace(launches[0], origin=declared), declared, target, geometry)
        return replace(lowered, launch=launches[0] if launches[0].owns_grid else None)
    phases = []
    for legal in launches:
        taken = tuple((buffer_name(each), TensorType(il.element(each.ptr.type), 1)) for each in legal.workspaces)
        own = replace(declared, name=legal.name, workspaces=taken, cooperative=False)
        phases.append(Phase(lowered=backend.lower_legal(replace(legal, origin=own), own, target, geometry), il=legal))
    return replace(phases[0].lowered, kernel=declared, phases=tuple(phases))


def _launch_ir(ir: IrKernel, legal: il.Kernel) -> IrKernel:
    """The captured kernel with the signature the launch passes: the entry scalars the passes made constants leave the
    entry signature (a constant keyed by value is not an argument), so the backend marshals the rest."""
    kept = il.argument_constants(legal)
    return replace(ir, params=tuple(each for each in ir.params if each[0] not in kept))


def buffer_name(workspace: il.Workspace) -> str:
    """The name of the buffer behind a workspace: its pointer's name, which every launch that shares it spells alike."""
    if workspace.ptr.name is None:
        raise il.Refusal("workspace", "a workspace pointer has no name, so the launches cannot share one buffer")
    return workspace.ptr.name


def size_classes(target: Target, extents: tuple[int, ...]) -> Hashable:
    """The part of one tensor's size that can change the plan of a kernel that works on whole rows.

    It is how the rows of a loop over any of its extents, over all but the last, or over all of them fill the device,
    and how many they are where one is longer than a group of threads holds."""
    counts = [row_bucket(count, target) for count in (*extents, prod(extents[:-1]), prod(extents))]
    if outgrows_group(max(extents, default=0), target):
        return tuple(min(count, target.thread_slots) for count in counts)
    return tuple((crowding(count, target), count < target.units) for count in counts)


def holds_grid(launch: il.Kernel | None) -> bool:
    """Whether the grid pass folded the grid of a lowering's own `launch` onto x.

    Such a launch holds the grid of the call it was built for."""
    return launch is not None and any((each.pass_name, each.what) == ("grid", GRID_FOLDED) for each in launch.decisions)


def planned_blocks(launch: il.Kernel, scalars: Mapping[str, int | float]) -> Blocks:
    """The grid and the threads of a block that one launch of a plan evaluates to for a call.

    scalars: the entry scalars by name, and each tensor's extents by the ABI names `x_n0`."""
    grid, block = il.launch_extents(launch, scalars)
    return Blocks(*grid, threads=prod(block))


def workspace_sizes(phases: tuple[Phase, ...], scalars: Mapping[str, int | float]) -> dict[str, tuple[Dtype, int]]:
    """Each workspace of a plan by name, with its element type and the largest count any launch asks for: a workspace
    name is one buffer however many launches share it."""
    sizes: dict[str, tuple[Dtype, int]] = {}
    for phase in phases:
        for workspace in phase.il.workspaces:
            dtype = il.element(workspace.ptr.type)
            count = int(il.evaluate(phase.il, workspace.count, scalars))
            name = buffer_name(workspace)
            sizes[name] = (dtype, max(count, sizes[name][1] if name in sizes else 0))
    return sizes
