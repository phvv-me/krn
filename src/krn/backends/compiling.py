import threading
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .._internals.il import block_threads
from .._internals.launch import il_path
from ..compiler.admission import target_refusal
from ..compiler.exits import check_collectives
from ..compiler.ir import Breakpoint, Intrinsic
from ..compiler.numerics import check as check_numerics
from ..compiler.numerics import expressions, flush_rows
from ..compiler.plan import plan
from ..compiler.validity import walk
from ..compiler.wellformed import check as check_well_formed
from ..constants import PROGRAMS
from ..errors import CaptureError, Span, TargetError
from ..facts.targets import Feature, Target, all_targets
from ..frontend.geometry import MAX_CLUSTER, Blocks
from ..runtime.budget import BoundedMap
from .backend import Backend
from .lowered import Lowered, launch_digest

if TYPE_CHECKING:
    from .._internals.il import Kernel as IlKernel
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from ..runtime.api import Event, HostArgument, Stream

CLUSTER_NAMES = ("cluster.", "dsmem.")


class Compiling[P](Backend):
    """A backend that prints the legal IL and compiles each lowered kernel once a key into a program `P`.

    What every vendor shares is here: the checks a kernel crosses, the printing and the program table. A vendor declares
    its `family` of targets and its `route`, and writes `_built`, and `stage` or `launch`. The programs stay in a table
    every launch reads, so a program the table dropped is built again from the text."""

    @abstractmethod
    def _built(self, lowered: Lowered) -> P:
        """The program of `lowered`, compiled."""

    def __init__(self) -> None:
        self._programs: BoundedMap[str, P] = BoundedMap(PROGRAMS)
        self._programs_lock = threading.Lock()

    def _options(self, kernel: IrKernel, target: Target) -> tuple[str, ...]:
        """The options the toolchain compiles `kernel` with, or the refusal of a setting it does not take."""
        return ()

    def _program(self, lowered: Lowered) -> P:
        """The program of `lowered`, built on the first call for its key and kept after."""
        with self._programs_lock:
            if (program := self._programs.get(lowered.key)) is None:
                program = self._programs[lowered.key] = self._built(lowered)
            return program

    def _refuse(self, kernel: IrKernel, target: Target) -> None:
        """Refuse by name what this backend alone does not build. The base refuses nothing."""

    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        """Check the kernel's form and its collectives, then the features, numbers, clusters and breakpoints the target
        or this backend lacks."""
        check_well_formed(kernel)
        check_collectives(kernel, target.warp_size)
        if (refusal := target_refusal(kernel, target)) is not None:
            raise refusal.error()
        check_numerics(kernel, target)
        _refuse_clusters(kernel, target, geometry)
        if not self.has_debugger and (sites := breakpoint_sites(kernel)):
            raise TargetError(
                f"breakpoint() in {kernel.name}",
                target.arch,
                f"the {self.name} backend has no device debugger, so a device breakpoint would not stop",
                f"remove the breakpoint, set PYTHONBREAKPOINT=0 to skip it, or {self.debug_instead}",
                span=sites[0],
            )
        self._refuse(kernel, target)

    def compile(self, lowered: Lowered) -> Lowered:
        self._program(lowered)
        return lowered

    def decisions(self, lowered: Lowered) -> tuple[tuple[str, str, str], ...]:
        shared = "planned static and dynamic shared memory per block, including alignment"
        return (
            ("route", *self.route),
            ("threads", str(lowered.threads), "threads per block the text was printed for"),
            ("shared", f"{lowered.shared_bytes} bytes" if lowered.shared_bytes is not None else "unknown", shared),
            *flush_rows(lowered.kernel, lowered.target),
        )

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        stream.admit(lowered.kernel.name, tuple(arguments))
        staged = self.stage(lowered, arguments, geometry, stream)
        assert staged is not None, f"the {self.name} backend stages every launch"
        return staged.submit(stream, arguments)

    def lower_legal(self, legal: IlKernel, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        if kernel.arch != target.arch:
            raise TargetError(
                f"kernel {kernel.name!r} captured for {kernel.arch}",
                target.arch,
                f"its instructions name {kernel.arch}, and lowering it for {target.arch} would mix the two",
                f"capture the kernel for {target.arch}, by launching it on a device of that architecture",
            )
        options = self._options(kernel, target)
        threads = block_threads(legal) or plan(kernel, geometry, target).threads
        debug = self.has_debugger and bool(breakpoint_sites(kernel))
        module = il_path.printed(legal, target, threads, lineinfo=True, debug=debug)
        if module.dynamic_shared and not self.dynamic_shared:
            raise TargetError(
                f"{module.dynamic_shared} bytes of dynamic shared memory for {kernel.name}",
                target.arch,
                f"the {self.name} backend binds no dynamic shared memory yet",
                "declare the shared arrays statically, so the printer sizes them in the text",
            )
        return Lowered(
            kernel=kernel,
            target=target,
            text=module.text(),
            options=options,
            threads=threads,
            digest=launch_digest(kernel),
            dynamic_shared=module.dynamic_shared,
            shared_bytes=module.arrays.total,
        )

    def may_admit(self, target: Target) -> bool:
        return isinstance(target, self.family)

    def targets(self) -> frozenset[Target]:
        return frozenset(filter(self.may_admit, all_targets()))


def breakpoint_sites(kernel: IrKernel) -> tuple[Span, ...]:
    """The source spans of the kernel's `breakpoint()` statements, which a device fault of its launches names."""
    return tuple(statement.span for statement in walk(kernel.body) if isinstance(statement, Breakpoint))


def _refuse_clusters(kernel: IrKernel, target: Target, geometry: Geometry) -> None:
    """Refuse a cluster launch the target cannot run, and a kernel that reads cluster ranks or shared memory under a
    launch with no cluster shape: its blocks run together only in the shape the launch states."""
    shape = geometry.cluster if isinstance(geometry, Blocks) else None
    if shape is not None and not target.has(Feature.CLUSTERS):
        raise TargetError(
            "a cluster launch",
            target.arch,
            "the blocks of a cluster run together, which this target does not do",
            "launch without cluster=, or use a target with thread block clusters (sm_90a and later)",
        )
    if shape is None and any(
        isinstance(found, Intrinsic) and found.name.startswith(CLUSTER_NAMES) for found in expressions(kernel)
    ):
        raise CaptureError(
            kernel.span,
            "a kernel that reads cluster ranks or shared memory runs only in a cluster launch, and this launch has no "
            "cluster shape: pass Blocks(..., cluster=(x, y, z)) with the shape the kernel was written for, each axis "
            f"1 to {MAX_CLUSTER} blocks",
        )
