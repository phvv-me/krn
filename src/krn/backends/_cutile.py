"""The cuTile backend: a tile-only kernel printed as the `cuda.tile` function that cuTile compiles and launches on the
caller's stream. The translator admits no thread-level statement; it names each refusal and points thread-level code
at cuda-python.

It admits Ampere, Ada and Blackwell. Hopper (sm_90a) is refused, since tileiras 13.2 has no sm_90. cuTile chooses the
block size and the instructions itself, and its Python API has no switch for fused multiply-add, flush-to-zero or
division, so the strict CUDA options are not claimed on this backend. This module imports anywhere: cuda-tile ships for
Linux only, so `krn._internals.cutile.stack` imports it inside the calls that need it.
"""

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from krn._internals.cutile.kernel_text import CuTileKernel
from krn._internals.cutile.refusal import Refusal
from krn._internals.cutile.stack import CuTileStack, Function
from krn._internals.passes import PASSES
from krn.backends.backend import Backend, refuse_cluster_launch, refuse_other_arch
from krn.backends.lowered import Lowered
from krn.backends.tile_launch import cuda_stream, launch_arguments, refuse_breakpoints
from krn.compiler import boundary
from krn.compiler.plan import plan
from krn.errors import TargetError
from krn.facts.targets import NV, Target, all_targets
from krn.frontend.memory import Tensor

if TYPE_CHECKING:
    from krn.compiler.ir import Kernel as IrKernel
    from krn.frontend.geometry import Geometry

    from ..runtime.api import Event, HostArgument, Stream

HOPPER = 90
AMPERE = 80  # the lowest compute capability the tile route admits: sm_75 falls to a named refusal, never to this route


class CuTileBackend(Backend):
    """Compiles each printed kernel once per key and launches it through cuda.tile."""

    name = "cutile"
    allocates_returns = False

    def __init__(self) -> None:
        self._functions: dict[str, Function] = {}  # by lowered key, compiled on the first call for the key
        self._functions_lock = threading.Lock()

    def unavailable_reason(self) -> str | None:
        if not CuTileStack.installed():
            return "cuda-tile is not installed, and it ships for Linux only, so no NVIDIA device is reachable here"
        if CuTileStack.devices() == 0:
            return "no NVIDIA device is visible to this process"
        return None

    def targets(self) -> frozenset[Target]:
        return frozenset(t for t in all_targets() if isinstance(t, NV) and t.sm >= AMPERE and t.sm != HOPPER)

    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        """Cross the passes every backend crosses, then print the kernel and drop the text, so every refusal the
        translator makes is raised here, before compilation."""
        refuse_cluster_launch(geometry, target, self.name)
        refuse_breakpoints(kernel, target, self.name)
        boundary.lower(kernel, target, PASSES)
        CuTileKernel.text(kernel)

    def lower(self, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        refuse_other_arch(kernel, target)
        return Lowered(kernel=kernel, target=target, text=CuTileKernel.text(kernel))

    def compile(self, lowered: Lowered) -> Lowered:
        self._function(lowered)
        return lowered

    def _function(self, lowered: Lowered) -> Function:
        """The cuTile function of a lowered kernel, compiled and registered on the first call for its key and kept
        after. Every launch takes its function here, so a function the table has dropped is compiled again from its
        text."""
        with self._functions_lock:
            if (function := self._functions.get(lowered.key)) is None:
                if not CuTileStack.installed():
                    raise _missing_package(lowered.target)
                function = self._functions[lowered.key] = CuTileStack.function(lowered.text, lowered.kernel.name)
            return function

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        function, kernel = self._function(lowered), lowered.kernel
        planned = plan(kernel, geometry, lowered.target, tile_threads=1)
        x, y, z = planned.grid
        threads = planned.threads
        if threads != 1:
            raise Refusal.threads(threads)
        if 0 not in (x, y, z):  # cuTile rejects an empty grid, and an empty launch has no work to queue
            CuTileStack.launch(
                cuda_stream(stream, self.name), (x, y, z), function, launch_arguments(kernel, arguments, self.name)
            )
        stream.keep(*(argument for argument in arguments if isinstance(argument, Tensor | np.ndarray)))
        return stream.record()


def _missing_package(target: Target) -> TargetError:
    return TargetError(
        "the cutile backend",
        target.arch,
        "cuda-tile is not installed, and it ships for Linux only",
        "install cuda-tile on Linux, or configure another backend",
    )


cutile = CuTileBackend()
