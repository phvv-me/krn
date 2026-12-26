from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar

from .. import debug
from ..compiler.dtypes import Dtype
from ..errors import TargetError
from ..facts.targets import Target
from ..runtime.compile_options import Opt

if TYPE_CHECKING:
    from .._internals.il import Kernel as IlKernel
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from ..frontend.kernel import Kernel
    from ..runtime.api import Device, Event, Graph, HostArgument, Launch, Stream
    from ..runtime.launcher import Launcher
    from .lowered import Lowered
    from .staged import Staged


def refuse_compile_level(vendor: str, level: Opt | None, target: Target, toolchain: str) -> None:
    """Refuse a compile optimization level that this backend does not pass to its toolchain. A level is named by its
    setting, `compile.<vendor>.opt`, so an accepted setting that the toolchain cannot take raises here instead of being
    ignored."""
    if level is None:
        return
    raise TargetError(
        f"compile.{vendor}.opt={level.value!r}",
        target.arch,
        f"{toolchain}, so the level cannot reach the compiler",
        f"leave compile.{vendor}.opt unset",
    )


def refuse_compile_setting(
    vendor: str, name: str, value: str | None, target: Target, reason: str, instead: str
) -> None:
    """Refuse a compile setting, `compile.<vendor>.<name>`, that this backend's toolchain does not take, by its name. An
    unset setting has nothing to refuse, and `instead` says which values the toolchain takes or that it takes none."""
    if value is None:
        return
    raise TargetError(f"compile.{vendor}.{name}={value!r}", target.arch, reason, instead)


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
        """Whether this machine can run the backend: its stack is installed and a device it serves is present."""
        return self.unavailable_reason() is None

    @abstractmethod
    def unavailable_reason(self) -> str | None:
        """What this machine lacks to run the backend and the remedy, or None."""

    def may_admit(self, target: Target) -> bool:
        """Whether `targets()` can hold `target`, answered without the hardware. `choose` asks this first, so a backend
        whose targets come from hardware discovery is never probed for a target it cannot build."""
        return True

    @abstractmethod
    def targets(self) -> frozenset[Target]:
        """The targets this backend admits. A launch on any other target is refused before it is captured."""

    def admits(self, target: Target) -> bool:
        """Whether this backend builds `target`. A device's target is its row corrected by the driver, so the answer
        is by architecture, which the correction keeps."""
        return self.may_admit(target) and target.arch in {row.arch for row in self.targets()}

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

    def graph[**P](self, device: Device, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """The graph `fn` records on this backend. A backend that records none refuses it by name, with the way out."""
        raise TargetError(
            f"graph replay on the {self.name} backend",
            device.target.arch,
            f"the {self.name} backend records no graph yet",
            "launch the kernels on a stream in order",
        )
