import threading
from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

from .._internals.launch import il_path
from ..facts.targets import Target
from .backend import Backend

if TYPE_CHECKING:
    from .._internals.il import Kernel as IlKernel
    from .._internals.nvvm.module import Module
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from .lowered import Lowered


class Compiling[P](Backend):
    """A backend that prints the legal IL and compiles each lowered kernel once a key into a program `P`.

    The programs stay in a table every launch reads, so a program the table dropped is built again from the text."""

    @abstractmethod
    def _built(self, lowered: Lowered) -> P:
        """The program of `lowered`, compiled."""

    @abstractmethod
    def _lowered(
        self, kernel: IrKernel, target: Target, geometry: Geometry, printed: Callable[[int], Module]
    ) -> Lowered:
        """The lowered kernel of the module `printed` gives for the threads of this launch."""

    def __init__(self) -> None:
        self._programs: dict[str, P] = {}
        self._programs_lock = threading.Lock()

    def _debug(self, kernel: IrKernel) -> bool:
        """Whether `kernel` is printed in its debug form, which only CUDA's backend builds."""
        return False

    def _program(self, lowered: Lowered) -> P:
        """The program of `lowered`, built on the first call for its key and kept after."""
        with self._programs_lock:
            if (program := self._programs.get(lowered.key)) is None:
                program = self._programs[lowered.key] = self._built(lowered)
            return program

    def compile(self, lowered: Lowered) -> Lowered:
        self._program(lowered)
        return lowered

    def lower_legal(self, legal: IlKernel, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        debug_build = self._debug(kernel)
        return self._lowered(
            kernel,
            target,
            geometry,
            lambda threads: il_path.printed(legal, target, threads, lineinfo=True, debug=debug_build),
        )
