from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar

from .. import debug
from ..compiler.dtypes import Dtype
from ..facts.targets import Target

if TYPE_CHECKING:
    from .._internals.il import Kernel as IlKernel
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from ..frontend.kernel import Kernel
    from ..runtime.api import Device, Event, HostArgument, Launch, Stream
    from ..runtime.launcher import Launcher
    from .lowered import Lowered
    from .staged import Staged


class Backend(ABC):
    """A compiler and launcher for a set of targets. Each backend is one instance, shared by every device it serves, and
    `name` is its one spelling: settings and messages use it."""

    debug_instead: ClassVar[str] = "run the kernel on an NVIDIA GPU under cuda-gdb"
    dynamic_shared: ClassVar[bool] = False
    family: ClassVar[type[Target]]
    has_debugger: ClassVar[bool] = False
    makes: ClassVar[frozenset[debug.Artifact]] = frozenset({debug.Artifact.IR, debug.Artifact.SOURCE})
    name: ClassVar[str]
    route: ClassVar[tuple[str, str]]
    source_suffix: ClassVar[str] = "ll"

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def is_available(self) -> bool:
        """Whether this machine can run the backend."""
        return self.unavailable_reason() is None

    @abstractmethod
    def unavailable_reason(self) -> str | None:
        """What this machine lacks to run the backend and the remedy, or None."""

    def admits(self, target: Target) -> bool:
        """Whether this backend builds `target`."""
        return isinstance(target, self.family)

    @abstractmethod
    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        """Raise the explained error of the first feature the target lacks; return None when it admits the kernel. The
        geometry is the launch the kernel runs with, which fixes the threads per block a backend may print into it."""

    @abstractmethod
    def lower_legal(self, legal: IlKernel, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        """The text this backend compiles the legal IL kernel `legal` to, for the launch `geometry`. `kernel` is the
        checked IR `legal` came from, which a launch reads its parameters and errors from."""

    def inspect(self, lowered: Lowered, kinds: frozenset[debug.Artifact]) -> dict[debug.Artifact, str | bytes]:
        """The artifacts of `kinds` beyond the IR and the text, each one this backend `makes`, from the build the launch
        uses. A backend that makes none has none to give."""
        return {}

    def decisions(self, lowered: Lowered) -> tuple[tuple[str, str, str], ...]:
        """The (what, value, why) rows of the choices this backend made for the plan `lowered` that the IR does not
        show, such as the threads per block or the static shared bytes."""
        return ()

    @abstractmethod
    def compile(self, lowered: Lowered) -> Lowered:
        """Compile once per key and return the lowered kernel that `launch` takes. The program stays in this instance,
        so only this backend can launch it."""

    @abstractmethod
    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        """Run the compiled kernel of `lowered` on the arguments. The event resolves when the work is done, or fails
        with its error."""

    def stage(
        self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream
    ) -> Staged | None:
        """The launch of these device tensors and numbers, encoded for resubmission."""
        return None

    def launcher[**P, R](
        self,
        device: Device,
        kernel: Kernel[P, R],
        launch: Launch | None = None,
        type_arguments: Mapping[str, Dtype] | None = None,
    ) -> Launcher[P]:
        """The launcher a device hands back for `kernel` on this backend."""
        from ..runtime.launcher import Launcher

        return Launcher(self, device, kernel, launch, type_arguments)
