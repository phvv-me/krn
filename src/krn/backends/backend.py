"""The contract each backend implements: what it admits, lowers, compiles and launches, and the refusals they share."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar

from .. import debug
from .._internals.il import Refusal
from ..compiler.dtypes import Dtype
from ..errors import TargetError
from ..facts.targets import Target
from ..frontend.geometry import Blocks
from ..runtime.compile_options import Opt

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from .._internals.il import Kernel as IlKernel
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from ..frontend.kernel import Kernel
    from ..runtime.api import Device, Event, Graph, HostArgument, Launch, Stream
    from ..runtime.launcher import Launcher
    from .lowered import Lowered
    from .staged import Staged


def refuse_other_arch(kernel: IrKernel, target: Target) -> None:
    """Refuse to lower a kernel for a target other than the one it was captured for: its instructions and printed module
    name the captured architecture, so they would not run as the target expects."""
    if kernel.arch != target.arch:
        raise TargetError(
            f"kernel {kernel.name!r} captured for {kernel.arch}",
            target.arch,
            f"it was captured for {kernel.arch}, and lowering it for {target.arch} would mix the two",
            f"capture the kernel for {target.arch}, by launching it on a device of that architecture",
        )


def refuse_compile_level(vendor: str, level: Opt | None, target: Target, toolchain: str) -> None:
    """Refuse a compile optimization level that this backend does not pass to its toolchain. A level is named by its
    setting, `compile.<vendor>.opt`, so an accepted setting that the toolchain cannot take raises here instead of being
    ignored. `toolchain` says what the backend's compiler takes, and the refusal names the setting."""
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


def refuse_cluster_launch(geometry: Geometry, target: Target, backend: str) -> None:
    """Refuse a launch with a cluster shape on a backend that models no clusters: its blocks run one at a time, and only
    cuda-python runs a cluster together."""
    if isinstance(geometry, Blocks) and geometry.cluster is not None:
        raise TargetError(
            "a cluster launch",
            target.arch,
            f"cluster launches run on cuda-python, and the {backend} backend models no clusters yet",
            "launch without cluster=, or configure the cuda-python backend",
        )


class Backend(ABC):
    """A compiler and launcher for a set of targets. Each backend is one instance, shared by every device it serves, and
    `name` is its one spelling: settings and messages use it. The builtins and the instances a vendor passes to
    `krn.backends.register` are what `resolve` finds by name and `serving` picks for a target."""

    name: ClassVar[str]
    own_source: ClassVar[bool] = False  # True for a backend that prints a source of its own in `lower`
    allocates_returns: ClassVar[bool] = True  # False: a launch cannot allocate the array a kernel returns yet
    makes: ClassVar[frozenset[debug.Artifact]] = frozenset({debug.Artifact.IR, debug.Artifact.SOURCE})
    source_suffix: ClassVar[str] = "py"  # the extension of the SOURCE text: Python here, `ll` for NVVM IR

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def is_available(self) -> bool:
        """Whether this machine can run the backend: its stack is installed and a device it serves is present."""
        return self.unavailable_reason() is None

    @abstractmethod
    def unavailable_reason(self) -> str | None:
        """Why this machine cannot run the backend, naming what is missing and the remedy, or None when it can run."""

    def may_admit(self, target: Target) -> bool:
        """Whether `targets()` can hold `target`, answered without the hardware. `choose` asks this first, so a backend
        whose targets come from hardware discovery is never probed for a target it cannot build."""
        return True

    @abstractmethod
    def targets(self) -> frozenset[Target]:
        """The targets this backend admits. A launch on any other target is refused before it is captured."""

    @abstractmethod
    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        """Raise the explained error of the first feature the target lacks; return None when it admits the kernel. The
        geometry is the launch the kernel runs with, which fixes the threads per block a backend may print into it."""

    def lower(self, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        """The source a backend that prints its own (`own_source`) compiles the checked kernel to."""
        raise NotImplementedError(f"the {self.name} backend prints the legal IL, not a source of its own")

    def lower_legal(self, legal: IlKernel, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        """The text this backend compiles the legal IL kernel `legal` to, for the launch `geometry`. `kernel` is the
        checked IR `legal` came from, which a launch reads its parameters and errors from. A backend that prints its own
        source refuses by name, and the build falls back to `lower`."""
        raise Refusal(
            f"the {self.name} backend",
            f"it prints its own source and not the legal IL, so {kernel.name} falls back to today's printer",
        )

    def inspect(self, lowered: Lowered, kinds: frozenset[debug.Artifact]) -> dict[debug.Artifact, str | bytes]:
        """The artifacts of `kinds` beyond the IR and the text, each one this backend `makes`, from the build the launch
        uses. A backend that makes none has none to give."""
        return {}

    def decisions(self, lowered: Lowered) -> tuple[tuple[str, str, str], ...]:
        """The (what, value, why) rows of the choices this backend made for the plan `lowered` that the IR does not
        show, such as the threads per block or the static shared bytes. They are read from the lowering the launch
        runs, never from a second one. A backend that makes none has no rows."""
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
        """The launch of these device tensors and numbers, encoded for resubmission.

        A later launch of the same arguments is then one submit. None for a launch that reads something back each
        time, and on a backend that encodes every launch."""
        return None

    def launcher[**P, R, S, **Q](
        self,
        device: Device,
        kernel: Kernel[P, R, S, Q],
        launch: Launch | None = None,
        configuration: DataclassInstance | None = None,
        type_arguments: Mapping[str, Dtype] | None = None,
    ) -> Launcher[P]:
        """The launcher a device hands back for `kernel` on this backend.

        `configuration` is passed first on every call when the kernel takes a record. `type_arguments` are the type
        parameters the call names by keyword."""
        # a local import: launcher imports the runtime, which imports this module, so a top-level import is a cycle
        from ..runtime.launcher import Launcher

        return Launcher(self, device, kernel, launch, configuration, type_arguments)

    def graph[**P](self, device: Device, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """The graph `fn` records on this backend. A backend that records none refuses it by name, with the way out."""
        raise TargetError(
            f"graph replay on the {self.name} backend",
            device.target.arch,
            f"the {self.name} backend records no graph yet",
            "launch the kernels on a stream in order",
        )
