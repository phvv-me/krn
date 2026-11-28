"""The IL path of a build: the checked IR of a launch through the bridge, the passes and legalization, to the text the
backend's `lower_legal` prints.

    captured IR -> bridge -> constants -> pairs -> chunks -> matrix -> tiles -> collectives -> planned stage (verified)
                -> legalize -> legal stage (verified by legalize) -> backend.lower_legal -> Lowered

A piece that cannot take a kernel raises an `il.Refusal` that names the node and why, and the build falls back to
today's `backend.lower`. So does a backend that prints its own source (it does not override `lower_legal`). Any other
exception of a piece is a bug of that piece and propagates. The fallback is scaffolding: it goes when the census shows
full coverage, and no user switch reaches it. `Trace` records the path a build took, which `explain()` shows with the
planned text.
"""

import logging
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from ...backends.lowered import Phase
from ...compiler.inline import after_refusal, for_lowering
from ...compiler.ir import TensorType
from ...errors import CaptureError
from ...facts.targets import Target
from .. import il
from ..dataclass import value
from ..il.bridge import bridge
from ..il.legal import legalize, spells_directly
from ..il.passes.chunks import ChunkPass
from ..il.passes.collectives import CollectivesPass
from ..il.passes.constants import ConstantsPass
from ..il.passes.matrix import MatrixPass
from ..il.passes.pairs import PairPass
from ..il.passes.tiles import TilesPass
from ..il.print import print_module
from ..il.size import SizeClass, chunk_count, row_bucket, size_class

if TYPE_CHECKING:
    from ...backends import Backend
    from ...backends.lowered import Lowered
    from ...compiler.dtypes import Dtype
    from ...compiler.ir import Kernel as IrKernel
    from ...frontend.geometry import Geometry
    from ..nvvm.module import Module

log = logging.getLogger(__name__)

_FORCED_OLD: ContextVar[bool] = ContextVar("krn_il_forced_old", default=False)


class Path(StrEnum):
    """The path a build took."""

    IL = auto()
    FALLBACK = auto()


@value
class Trace:
    """What one build left for `explain()`: the path it took, why it left the IL path, the kernel at the planned stage
    (None when the build never reached it), and the lowered kernel the backend printed from the legal IL (None on the
    fallback)."""

    path: Path
    reason: str = ""
    planned: il.Kernel | None = None
    lowered: Lowered | None = None

    @property
    def decision_rows(self) -> tuple[tuple[str, str, str], ...]:
        """What each pass chose, as the (what, value, why) rows `explain()` shows, where the size class and the level a
        region runs at are named. The cut points between classes are provisional, which a row says once."""
        if self.planned is None:
            return ()
        rows = tuple((f"il {each.pass_name}", each.what, each.why) for each in self.planned.decisions)
        if not any("size class" in what + why for _, what, why in rows):
            return rows
        note = (
            "size class",
            "provisional",
            "the cut points are first values in il/size.py that the test phase calibrates",
        )
        return (*rows, note)

    @property
    def planned_text(self) -> str:
        """The planned kernel as IL text, empty when the build never reached the planned stage. It is formatted when
        `explain()` asks, so a launch pays nothing for it."""
        return "" if self.planned is None else il.format_kernel(self.planned)


def signature() -> str:
    """What the IL path adds to the launcher's cache key: whether a script forced today's printer. The pieces are one
    source tree, so the rest of what the path depends on is in the kernel, its arguments and the settings."""
    return "old" if _FORCED_OLD.get() else "il"


@contextmanager
def old_path() -> Generator[None]:
    """Build every kernel in this scope on today's printer, so a script can compare the two paths text for text. This
    is a tool of the integration scripts, not a setting: no launch of a user reaches it."""
    token = _FORCED_OLD.set(True)
    try:
        yield
    finally:
        _FORCED_OLD.reset(token)


def printed(legal: il.Kernel, target: Target, lanes: int, *, lineinfo: bool = False, debug: bool = False) -> Module:
    """The module of the legal kernel `legal` launched with `lanes` threads per block, which a backend's `lower_legal`
    turns into its `Lowered`. The line tables and the debug form are the backend's to ask for, as of `KernelPrinter`."""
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
) -> tuple[Lowered, Trace]:
    """The lowering of the checked kernel `ir` that a launch runs and `krn.debug.emit` shows: the IL path where every
    piece takes the kernel, else `backend.lower`. `threads` is the threads per block of `geometry`. The entry scalars
    in `values` are the ones the plan is keyed by (the entry ints the capture folded, and the `pins` declared `Const`):
    the constants pass makes each a constant and drops it from the entry signature. `scalars` are the entry scalars and
    each tensor's extents by ABI name (`x_n0`), from which the chunk pass reads the size class of the rows; a lowering
    with no arguments (an emission) has none, and plans the rows as few, the chunk pass's own default. The trace says
    which path ran, and why not the IL one."""
    trace = _run(ir, backend, target, geometry, threads, values or {}, pins, scalars)
    # the IL path reads a scan as it is; today's printers read each scan as its fallback, or refuse one that has none
    if trace.lowered is not None:
        return trace.lowered, trace
    try:
        return backend.lower(for_lowering(ir), target, geometry), trace
    except CaptureError as error:  # today's path refused as well: the refusal that came first is named first
        raise after_refusal(error, trace.reason) from None


def _run(
    ir: IrKernel,
    backend: Backend,
    target: Target,
    geometry: Geometry,
    threads: int,
    values: Mapping[str, int | float],
    pins: frozenset[str],
    scalars: Mapping[str, int | float] | None,
) -> Trace:
    """Run the IL path on `ir`. The trace holds the lowered kernel when every piece took it, and the refusal that sends
    the build to `backend.lower` otherwise."""
    if _FORCED_OLD.get():
        return Trace(path=Path.FALLBACK, reason="forced by a script, for a text comparison")
    context = il.Context(target=target, geometry=geometry, threads=threads)
    planned = None
    try:
        kernel = bridge(ir, context)
        # SPEC ruling 6: chunks read the declared reductions, so they follow constants; matrix emits the tile loads
        # and stores that tiles lowers; collectives take what tiles leaves, keeping what the target spells whole
        for each in (
            ConstantsPass(values, pins),
            PairPass(),
            ChunkPass(scalars),
            MatrixPass(),
            TilesPass(),
            CollectivesPass(spells_directly(target)),
        ):
            kernel = each.run(kernel, context)
        planned = _planned(kernel, target)
        legal = legalize(planned, context)
        launches = legal.launches if isinstance(legal, il.Dispatches) else (legal,)
        lowered_kernel = _printed_launches(ir, backend, target, geometry, launches)
    except il.Refusal as refused:
        log.debug("%s: the IL path refused, falling back to today's printer: %s", ir.name, refused)
        return Trace(path=Path.FALLBACK, reason=str(refused), planned=planned)
    log.debug("%s: built on the IL path", ir.name)
    return Trace(path=Path.IL, planned=planned, lowered=lowered_kernel)


def _planned(kernel: il.Kernel, target: Target) -> il.Kernel:
    """The kernel the passes left, as the planned stage: the verifier of that stage decides whether it is one, and names
    the first node that does not belong, and the block-shared bytes of the whole kernel against `target`. No pass flips
    the stage itself, so it is flipped here, where it is checked."""
    candidate = replace(kernel, stage=il.Stage.PLANNED)
    il.verify.planned(candidate, target)
    return candidate


def _printed_launches(
    ir: IrKernel, backend: Backend, target: Target, geometry: Geometry, launches: tuple[il.Kernel, ...]
) -> Lowered:
    """The lowering of the legal `launches` of one kernel (a grid barrier splits a kernel into several, which run in
    order and share workspaces). One launch with no workspace is the kernel as it is. Otherwise each launch is printed
    as a kernel of its own, whose signature is the declared one followed by one 1-D tensor for each workspace it names,
    and the plan holds them as phases under the declared signature: the launcher allocates each workspace once, at the
    largest count any launch asks for, and launches the phases in order on one stream. A launch whose rows the chunk
    pass put on the grid keeps its IL kernel, since its grid is the plan's and no longer the caller's geometry."""
    declared = _launch_ir(ir, launches[0])
    if len(launches) == 1 and not launches[0].workspaces:
        lowered = backend.lower_legal(replace(launches[0], origin=declared), declared, target, geometry)
        rows_on_grid = any(
            each.pass_name == "chunks" and each.what == "rows loop on the grid" for each in launches[0].decisions
        )
        return replace(lowered, launch=launches[0] if rows_on_grid else None)
    phases = []
    for legal in launches:
        own = replace(declared, name=legal.name, params=(*declared.params, *_workspace_params(legal)))
        phases.append(Phase(lowered=backend.lower_legal(replace(legal, origin=own), own, target, geometry), il=legal))
    return replace(phases[0].lowered, kernel=declared, phases=tuple(phases))


def _launch_ir(ir: IrKernel, legal: il.Kernel) -> IrKernel:
    """The captured kernel with the signature the launch passes: the entry scalars the passes made constants leave the
    entry signature (a constant keyed by value is not an argument), so the backend marshals the rest."""
    kept = il.argument_constants(legal)
    return replace(ir, params=tuple(each for each in ir.params if each[0] not in kept))


def _workspace_params(legal: il.Kernel) -> tuple[tuple[str, TensorType], ...]:
    """The 1-D tensor parameter each workspace of a launch takes after the declared parameters, named by its pointer."""
    return tuple(
        (buffer_name(workspace), TensorType(il.element(workspace.ptr.type), 1)) for workspace in legal.workspaces
    )


def buffer_name(workspace: il.Workspace) -> str:
    """The name of the buffer behind a workspace: its pointer's name, which every launch that shares it spells alike."""
    if workspace.ptr.name is None:
        raise il.Refusal("workspace", "a workspace pointer has no name, so the launches cannot share one buffer")
    return workspace.ptr.name


def size_classes(
    target: Target, extents: tuple[int, ...], rows: int, threads: int
) -> tuple[tuple[SizeClass, int], ...]:
    """The size class and the chunk count of each extent of one tensor, for a launch of `threads` threads a block over
    `rows` rows (SPEC ruling 11): the part of a size that can change a plan. A new extent in the same class and chunks
    reuses the plan, so the launcher keys by this and never by the extent, and the rows by their power-of-two bucket,
    which is the count the chunk pass sizes its chunks by. The cut points are provisional: they are first values that
    the test phase calibrates, in `il/size.py`."""
    bucket = row_bucket(rows)
    return tuple(
        (
            size_class(extent, target.group_width, threads, bucket, target.resident_blocks),
            chunk_count(extent, threads, bucket, target.resident_blocks),
        )
        for extent in extents
    )


def extents(launch: il.Kernel, scalars: Mapping[str, int | float]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The grid (in blocks) and block (in threads) of one launch of a plan for this call, evaluated from `scalars`: the
    entry scalars by name and each tensor's extents by the ABI names `x_n0`."""
    return il.launch_extents(launch, scalars)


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
