"""The CuTe DSL backend: a tile-only kernel printed as a `cute.kernel` in which each thread owns one element of its
block's tile, launched by a jit host that CuTe DSL compiles for the grid and the argument types.

It admits sm_86 and sm_89, the two cards the CuTe trial measured; other cards are refused at admission until they are
measured. Before each launch it proves that every tile lies inside its tensor, since CuTe DSL has no padded load and no
skipped store, and it refuses a launch that would run past an end. The translator admits no thread-level statement and
points thread-level code at cuda-python. This module imports anywhere: nvidia-cutlass-dsl ships for Linux only, so
`krn._internals.cute.stack` imports it inside the calls that need it.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from krn._internals.cute.bounds import Shapes
from krn._internals.cute.kernel_text import CuTeKernel
from krn._internals.cute.printed import Printed
from krn._internals.cute.refusal import Refusal
from krn._internals.cute.stack import CuteStack, Function
from krn._internals.passes import PASSES
from krn.backends.backend import Backend, refuse_cluster_launch, refuse_other_arch
from krn.backends.lowered import Lowered
from krn.backends.tile_launch import Argument, cuda_stream, launch_arguments, refuse_breakpoints
from krn.compiler import boundary
from krn.compiler.plan import plan
from krn.errors import TargetError
from krn.facts.targets import NV, Target, all_targets
from krn.frontend.memory import Tensor
from krn.runtime.cuda_launch import LaunchTensor

if TYPE_CHECKING:
    from krn.compiler.ir import Kernel as IrKernel
    from krn.frontend.geometry import Geometry

    from ..runtime.api import Event, HostArgument, Stream

MEASURED_SM = frozenset({86, 89})
type Signature = tuple[str, tuple[int, int, int], tuple[tuple[tuple[str, ...], tuple[int, ...]], ...]]


class CuteBackend(Backend):
    """Prints each kernel once per key, compiles its jit host once per grid and argument shapes, and launches it
    through CuTe DSL."""

    name = "cute"
    allocates_returns = False

    def __init__(self) -> None:
        self._kernels: dict[str, IrKernel] = {}
        self._functions: dict[Signature, Function] = {}

    def unavailable_reason(self) -> str | None:
        if not CuteStack.installed():
            return (
                "nvidia-cutlass-dsl is not installed, and it ships for Linux only: no NVIDIA device is reachable here"
            )
        if CuteStack.devices() == 0:
            return "no NVIDIA device is visible to this process"
        return None

    def targets(self) -> frozenset[Target]:
        return frozenset(t for t in all_targets() if isinstance(t, NV) and t.sm in MEASURED_SM)

    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        """Cross the passes every backend crosses, then print the kernel and drop the text, so every refusal the
        translator makes is raised here, before compilation."""
        refuse_cluster_launch(geometry, target, self.name)
        refuse_breakpoints(kernel, target, self.name)
        boundary.lower(kernel, target, PASSES)
        CuTeKernel.emit(kernel)

    def lower(self, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        refuse_other_arch(kernel, target)
        return Lowered(kernel=kernel, target=target, text=CuTeKernel.emit(kernel).text)

    def compile(self, lowered: Lowered) -> Lowered:
        if not CuteStack.installed():
            raise _missing_package(lowered.target)
        self._kernels[lowered.key] = lowered.kernel
        return lowered

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        kernel = self._kernels[lowered.key]
        planned = plan(kernel, geometry, lowered.target, tile_threads=1)
        x, y, z = planned.grid
        threads = planned.threads
        if threads != 1:
            raise Refusal.threads(threads)
        grid = (x, y, z)
        if 0 not in grid:  # an empty grid has no work to queue, and CuTe DSL refuses a zero-sized launch
            printed = CuTeKernel.emit(kernel)
            converted = launch_arguments(kernel, arguments, self.name)
            shapes: Shapes = {
                (name,): argument.view.shape
                for (name, _), argument in zip(kernel.params, arguments, strict=True)
                if isinstance(argument, LaunchTensor)
            }
            for bound in printed.bounds:
                bound.check(shapes, grid)
            function = self._function(lowered.key, printed, grid, converted, stream, shapes)
            CuteStack.launch(cuda_stream(stream, self.name), function, converted)
        stream.keep(*(argument for argument in arguments if isinstance(argument, Tensor | np.ndarray)))
        return stream.record()

    def _function(
        self,
        key: str,
        printed: Printed,
        grid: tuple[int, int, int],
        arguments: Sequence[Argument],
        stream: Stream,
        shapes: Shapes,
    ) -> Function:
        """The compiled host for one grid and one set of argument shapes, compiled once and kept in this instance."""
        signature = (key, grid, tuple(sorted(shapes.items())))
        if signature not in self._functions:
            self._functions[signature] = CuteStack.compile(
                printed.module(grid), printed.name, arguments, cuda_stream(stream, self.name)
            )
        return self._functions[signature]


def _missing_package(target: Target) -> TargetError:
    return TargetError(
        "the cute backend",
        target.arch,
        "nvidia-cutlass-dsl is not installed, and it ships for Linux only",
        "install nvidia-cutlass-dsl on Linux, or configure another backend",
    )


cute = CuteBackend()
